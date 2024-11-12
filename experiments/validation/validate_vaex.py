"""Validate the integrity of the VaexSpectraDataset.

We want to do a pass through the dataset and validate that the data is consistent.
"""

from alphapeptseq.dataset.dataset import VaexSpectraDataset


from torch.utils.data import DataLoader
from alphapeptseq.dataset.collate import custom_collate
from tqdm.rich import tqdm
from loguru import logger
import time
def main():
    dataset = VaexSpectraDataset(root_dir="data/metaptcm_mem_mapped/v0.1/")
    dataloader = DataLoader(dataset, batch_size=128, num_workers=24, collate_fn=custom_collate)
    tic = time.time()
    sample = dataset[0]
    toc = time.time()
    logger.info(f"Time to load sample: {toc - tic} seconds")
    logger.info(f"Sample: {sample}")
    logger.info(f"Validating dataset with {len(dataset)} spectra")
    for i, item in enumerate(tqdm(dataloader)):
        pass

if __name__ == "__main__":
    main()
