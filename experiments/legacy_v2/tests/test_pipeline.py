"""Synthetic CPU contract tests; not evidence of real-data/TPU accuracy."""
import csv
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from common.datasets_and_eval import (
    LabeledSegDataset, UnlabeledMeanTeacherDataset, SimCLRPairDataset,
    ImageOnlyDataset, read_semi_split, verify_geographic_manifest,
    evaluate_segmentation, predict_full_image, save_nc_visualizations,
)
from common.unet_model import UNetWithFCNHead
from common.xla_compat import get_device
import exp_A_supervised_fewshot as experiment

torch.set_num_threads(1)


def fixture(root,nc=False):
    rows=[]
    for split,count in [("train",10),("val",1),("test",1)]:
        for i in range(count):
            name=f"{split}_{i}.png"
            mask=np.zeros((32,40),dtype=np.uint8)
            mask[8:24,10:30]=1
            image=np.zeros((32,40,3),dtype=np.uint8)
            image[...,0]=mask*255
            for kind,array in [("images",image),("masks_mmseg",mask)]:
                target=root/kind/split/name
                target.parent.mkdir(parents=True,exist_ok=True)
                Image.fromarray(array).save(target)
            rows.append(dict(chip=name,split=split,block=f"{split}_{i}",
                             city={"train":"Raleigh","val":"Durham","test":"Charlotte"}[split]))
    with (root/"split.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    labeled=[dict(image=f"images/train/train_{i}.png",mask=f"masks_mmseg/train/train_{i}.png") for i in range(2)]
    unlabeled=[dict(image=f"images/train/train_{i}.png") for i in range(2,10)]
    manifest=dict(l_ratio=.2,seeds={"42":dict(labeled=labeled,unlabeled=unlabeled)})
    (root/"semi_splits.json").write_text(json.dumps(manifest))
    return manifest


class Contracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)/"vegas"
        self.manifest=fixture(self.root)
        self.device=get_device("cpu")

    def tearDown(self): self.tmp.cleanup()

    def dataset(self,**kwargs):
        return LabeledSegDataset(self.root,self.root/"semi_splits.json",**kwargs)

    def test_split_and_missing_manifest(self):
        self.assertEqual(len(self.dataset()),2)
        with self.assertRaises(ValueError): LabeledSegDataset(self.root)
        self.manifest["seeds"]["42"]["unlabeled"][0]["image"]="images/train/train_0.png"
        (self.root/"semi_splits.json").write_text(json.dumps(self.manifest))
        with self.assertRaises(ValueError): self.dataset()

    def test_no_mask_key_in_unlabeled(self):
        self.manifest["seeds"]["42"]["unlabeled"][0]["mask"]="bad"
        (self.root/"semi_splits.json").write_text(json.dumps(self.manifest))
        with self.assertRaises(ValueError): self.dataset()

    def test_raw_masks_and_missing_pair_rejected(self):
        p=self.root/"masks_mmseg/train/train_0.png"
        Image.fromarray(np.full((32,40),255,dtype=np.uint8)).save(p)
        with self.assertRaises(ValueError): self.dataset()
        p.unlink()
        with self.assertRaises(FileNotFoundError): self.dataset()

    def test_padding_alignment_and_full_validation(self):
        random.seed(42)
        sample=self.dataset(img_size=64)[0]
        self.assertEqual(tuple(sample["mask"].shape),(64,64))
        self.assertTrue((sample["mask"]==255).any())
        red=sample["image"][0]
        valid=sample["mask"]!=255
        self.assertTrue(torch.equal((red[valid]>0),sample["mask"][valid].bool()))
        full=LabeledSegDataset(self.root,split="val",is_train=False)[0]
        self.assertEqual(tuple(full["mask"].shape),(32,40))

    def test_unlabeled_and_simclr_only_open_images(self):
        paths=list((self.root/"images/train").glob("*.png"))
        original=Image.open
        opened=[]
        def checked(path,*a,**kw):
            opened.append(str(path));self.assertIn("images",Path(path).parts)
            return original(path,*a,**kw)
        with patch("PIL.Image.open",side_effect=checked):
            self.assertEqual(set(UnlabeledMeanTeacherDataset(paths,32)[0]),{"weak_img","strong_img"})
            self.assertEqual(set(SimCLRPairDataset(paths,32)[0]),{"view1","view2"})
        self.assertEqual(len(opened),2)

    def test_city_validation(self):
        verify_geographic_manifest(self.root,nc=True)
        p=self.root/"split.csv"
        p.write_text(p.read_text().replace("Charlotte","Durham"))
        with self.assertRaises(ValueError): verify_geographic_manifest(self.root,nc=True)

    def test_forward_backward_and_strict_encoder(self):
        model=UNetWithFCNHead(base_channels=8)
        output=model(torch.randn(2,3,33,35))
        self.assertEqual(tuple(output.shape),(2,2,33,35))
        from mmseg.models import UNet, FCNHead
        self.assertIsInstance(model.segmentor.backbone, UNet)
        self.assertIsInstance(model.segmentor.decode_head, FCNHead)
        losses=model.compute_loss(torch.randn(2,3,32,32),torch.zeros(2,32,32,dtype=torch.long))
        losses['loss'].backward()
        self.assertTrue(any(p.grad is not None for p in model.segmentor.auxiliary_head.parameters()))
        model.load_encoder_weights(model.encoder.state_dict())
        with self.assertRaises(RuntimeError): model.load_encoder_weights({})

    def test_full_image_metrics_and_unlabeled_visualization(self):
        class Perfect(torch.nn.Module):
            def forward(self,x):
                red=x[:,0:1]*.229+.485
                return torch.cat([.5-red,red-.5],1)*20
        model=Perfect()
        dataset=LabeledSegDataset(self.root,split="test",is_train=False)
        metrics=evaluate_segmentation(model,DataLoader(dataset,batch_size=1),self.device,
                                      save_dir=Path(self.tmp.name)/"plots",tile_size=32)
        self.assertEqual(metrics["building_iou"],1.0)
        self.assertEqual(metrics["tp"]+metrics["tn"],32*40)
        images=ImageOnlyDataset(list((self.root/"images/test").glob("*.png")))
        with self.assertRaises(ValueError):
            evaluate_segmentation(model,DataLoader(images,batch_size=1),self.device,tile_size=32)
        save_nc_visualizations(model,DataLoader(images,batch_size=1),Path(self.tmp.name)/"no_gt",self.device,tile_size=32)
        self.assertEqual(len(list((Path(self.tmp.name)/"no_gt").glob("*.png"))),1)

    def args(self,out):
        return ["--vegas_root",str(self.root),"--work_dir",str(out),"--device","cpu",
                "--batch_size","2","--img_size","32","--base_channels","8"]

    def test_smoke_and_resume_completed(self):
        out=Path(self.tmp.name)/"run"
        args=self.args(out)+["--smoke_test"]
        result=experiment.main(args)
        self.assertEqual(result["config"]["train_labeled"],2)
        self.assertIn("Not accessed",result["nc_status"])
        ckpt=out/"seed_42/smoke/latest_model.pth"
        self.assertEqual(torch.load(ckpt,weights_only=True)["iter"],20)
        experiment.main(args+["--resume",str(ckpt)])

    def test_interrupted_resume_and_formal_nc(self):
        nc=Path(self.tmp.name)/"nc";fixture(nc,True)
        out=Path(self.tmp.name)/"resume_run"
        args=self.args(out)+["--nc_root",str(nc),"--max_iters","8","--val_interval","4"]
        real_step=experiment.optimizer_step
        calls=0
        def interrupted(opt):
            nonlocal calls
            calls+=1
            if calls==5: raise RuntimeError("simulated interruption")
            real_step(opt)
        with patch.object(experiment,"optimizer_step",side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError,"simulated interruption"):
                experiment.main(args)
        latest=out/"seed_42/formal/latest_model.pth"
        result=experiment.main(args+["--resume",str(latest)])
        self.assertIn("nc_charlotte_protocol1_metrics",result)
        uninterrupted=Path(self.tmp.name)/"continuous"
        experiment.main(self.args(uninterrupted)+["--nc_root",str(nc),"--max_iters","8","--val_interval","4"])
        a=torch.load(latest,weights_only=True)["state_dict"]
        b=torch.load(uninterrupted/"seed_42/formal/latest_model.pth",weights_only=True)["state_dict"]
        self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))


if __name__=="__main__": unittest.main(verbosity=2)
