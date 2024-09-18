import torch
from torch.nn.utils.rnn import pad_sequence


def custom_collate(batch):
    """
    Custom collate function for batching data in a PyTorch DataLoader.

    This function handles variable-length data by padding sequences and
    organizing the batch into a dictionary of tensors.

    Parameters
    ----------
    batch : list
        List of dictionaries, each containing data for a single item.

    Returns
    -------
    dict
        A dictionary containing batched and padded data.

    Notes
    -----
    This function pads variable-length data (mzs and intensities) and
    converts other data to appropriate tensor types.
    """
    fixed_data = {k: [] for k in batch[0].keys() if k not in ["mzs", "intensities"]}
    mzs = []
    intensities = []

    for item in batch:
        for k in fixed_data.keys():
            fixed_data[k].append(item[k])
        mzs.append(torch.tensor(item["mzs"], dtype=torch.float32))
        intensities.append(torch.tensor(item["intensities"], dtype=torch.float32))

    for k in fixed_data.keys():
        if isinstance(fixed_data[k][0], (int, float)):
            fixed_data[k] = torch.tensor(fixed_data[k])
        elif isinstance(fixed_data[k][0], str):
            pass
        else:
            try:
                fixed_data[k] = torch.tensor(fixed_data[k])
            except TypeError:
                pass  # Keep as list if tensor conversion fails

    # Pad variable-length data
    mzs_padded = pad_sequence(mzs, batch_first=True)
    intensities_padded = pad_sequence(intensities, batch_first=True)

    # Add padded data to the result
    fixed_data["mzs"] = mzs_padded
    fixed_data["intensities"] = intensities_padded

    return fixed_data
