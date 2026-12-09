"""Actual MMSegmentation UNet + FCNHead, used by the existing XLA loop.

No local reimplementation, dependency stubs, or fallback model. Installed
MMSegmentation 1.2.2 and compatible compiled MMCV are required. Official
fcn_unet_s5-d16 layout; SyncBN is changed to BN for a single process.
Data are already normalized RGB tensors; do not normalize them again.
"""
from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F


def model_config(in_channels=3, num_classes=2, base_channels=64, dropout=.1,
                 norm_type="BN", auxiliary=True):
    if norm_type not in {"BN", "SyncBN"}:
        raise ValueError("Use BN for single-process runs, SyncBN for supported distributed GPU runs")
    norm = dict(type=norm_type, requires_grad=True)
    return dict(
        type="EncoderDecoder",
        backbone=dict(type="UNet", in_channels=in_channels, base_channels=base_channels,
                      num_stages=5, strides=(1,1,1,1,1), enc_num_convs=(2,2,2,2,2),
                      dec_num_convs=(2,2,2,2), downsamples=(True,True,True,True),
                      enc_dilations=(1,1,1,1,1), dec_dilations=(1,1,1,1),
                      with_cp=False, conv_cfg=None, norm_cfg=deepcopy(norm),
                      act_cfg=dict(type="ReLU"), upsample_cfg=dict(type="InterpConv"),
                      norm_eval=False),
        decode_head=dict(type="FCNHead", in_channels=base_channels, in_index=4,
                         channels=base_channels, num_convs=1, concat_input=False,
                         dropout_ratio=dropout, num_classes=num_classes,
                         norm_cfg=deepcopy(norm), align_corners=False,
                         loss_decode=dict(type="CrossEntropyLoss",use_sigmoid=False,loss_weight=1.0,
                                          avg_non_ignore=True)),
        auxiliary_head=dict(type="FCNHead", in_channels=base_channels*2, in_index=3,
                            channels=base_channels, num_convs=1, concat_input=False,
                            dropout_ratio=dropout, num_classes=num_classes,
                            norm_cfg=deepcopy(norm), align_corners=False,
                            loss_decode=dict(type="CrossEntropyLoss",use_sigmoid=False,loss_weight=.4,
                                             avg_non_ignore=True)) if auxiliary else None,
        train_cfg=dict(), test_cfg=dict(mode="whole"))


class UNetWithFCNHead(nn.Module):
    """Compatibility wrapper around the real mmseg EncoderDecoder instance.

External sliding-window evaluation uses the main head only. compute_loss()
adds the auxiliary head with weight 0.4 by default. Native modules perform all
feature extraction and decoding; the custom loop computes tensor-only CE to
avoid mmseg's metric/data-sample bookkeeping in an XLA training step.
"""
    def __init__(self, in_channels=3, num_classes=2, base_channels=64,
                 dropout=.1, norm_type="BN", auxiliary=True):
        super().__init__()
        try:
            import mmseg
            from mmseg.models import EncoderDecoder
            from mmengine.registry import init_default_scope
        except (ImportError, AssertionError, OSError) as exc:
            raise RuntimeError(
                "Cannot import native MMSegmentation. Run check_environment.py. "
                "Use mmsegmentation==1.2.2, mmengine>=0.5,<1, compiled mmcv>=2.0,<2.2. "
                "mmcv-lite may fail on mmcv._ext during upstream imports; no fallback is used."
            ) from exc
        if mmseg.__version__ != "1.2.2":
            raise RuntimeError(f"Expected mmsegmentation 1.2.2, got {mmseg.__version__}")
        init_default_scope("mmseg")
        self.config = model_config(in_channels,num_classes,base_channels,dropout,norm_type,auxiliary)
        build = deepcopy(self.config)
        build.pop("type")
        self.segmentor = EncoderDecoder(**build)
        self.segmentor.init_weights()

    @property
    def encoder(self):
        # Native UNet includes its own decoder; pretrain only its encoder stages.
        return self.segmentor.backbone.encoder

    def _pad(self, x):
        h,w = x.shape[-2:]
        return F.pad(x,(0,(-w)%16,0,(-h)%16)),(h,w)

    def encode(self, x):
        """Deepest native encoder feature for optional later SimCLR training."""
        x,_ = self._pad(x)
        for stage in self.encoder:
            x = stage(x)
        return x

    def forward(self,x):
        padded,(h,w) = self._pad(x)
        logits = self.segmentor(padded, mode="tensor")
        return logits[..., :h, :w]

    def compute_loss(self, images, masks):
        padded,(h,w) = self._pad(images)
        features = self.segmentor.extract_feat(padded)
        logits = self.segmentor.decode_head(features)[..., :h, :w]
        main = F.cross_entropy(logits,masks,ignore_index=255)
        aux = main.new_zeros(())
        if self.segmentor.with_auxiliary_head:
            aux_logits = self.segmentor.auxiliary_head(features)
            aux_logits = F.interpolate(aux_logits,size=padded.shape[-2:],mode="bilinear",align_corners=False)
            aux = F.cross_entropy(aux_logits[..., :h, :w],masks,ignore_index=255)
        return dict(loss=main + .4*aux, main_loss=main, auxiliary_loss=aux)

    def load_encoder_weights(self,state_dict):
        self.encoder.load_state_dict(state_dict,strict=True)
