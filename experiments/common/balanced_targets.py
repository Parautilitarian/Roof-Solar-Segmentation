"""Exact 1:1 target exposure across consecutive pairs of full batches."""
import torch
from torch.utils.data import DataLoader


class BalancedTargetLoader:
    def __init__(self, datasets, batch_size, seed):
        if set(datasets) != {'CT','NY'} or any(len(ds)<batch_size for ds in datasets.values()):
            raise ValueError('Each target must have at least one complete unlabeled batch')
        self.loaders = {domain: DataLoader(datasets[domain], batch_size=batch_size,
                         shuffle=True, drop_last=True, num_workers=0,
                         generator=torch.Generator().manual_seed(seed+offset))
                        for domain,offset in [('CT',3000),('NY',4000)]}

    def __iter__(self):
        def cycle(loader):
            while True:
                yield from loader
        streams = {d:cycle(loader) for d,loader in self.loaders.items()}
        while True:
            for domain in ('CT','NY'):
                batch = next(streams[domain])
                batch['domain'] = domain
                yield batch
