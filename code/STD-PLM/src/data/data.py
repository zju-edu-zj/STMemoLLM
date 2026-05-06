import torch
import torch.utils.data

from data.dataprovider import (
    NYCTAXIProvider,
    PEMSFLOWProvider,
    PEMSMISSINGProvider,
    UrbanContinuousProvider,
    UrbanNPZSplitProvider,
)


data_dict = {
    'PEMS08FLOW': PEMSFLOWProvider,
    'PEMS04FLOW': PEMSFLOWProvider,
    'PEMS03FLOW': PEMSFLOWProvider,
    'PEMS07FLOW': PEMSFLOWProvider,
    'PEMS08MISSING': PEMSMISSINGProvider,
    'PEMS04MISSING': PEMSMISSINGProvider,
    'PEMS03MISSING': PEMSMISSINGProvider,
    'PEMS07MISSING': PEMSMISSINGProvider,
    'NYCTAXI': NYCTAXIProvider,
    'CHITAXI': NYCTAXIProvider,
    'METRLA': UrbanContinuousProvider,
    'PEMSBAY': UrbanContinuousProvider,
    'TAXIPICK': UrbanNPZSplitProvider,
    'TAXIDROP': UrbanNPZSplitProvider,
    'BIKEPICK': UrbanNPZSplitProvider,
    'BIKEDROP': UrbanNPZSplitProvider,
}


def data_loader(dataset, batch_size, shuffle=True, drop_last=True, seed=None):
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        generator=generator,
    )
    return dataloader



def load_data(
    dataset,
    batch_size,
    sample_len,
    output_len,
    window_size,
    input_dim,
    output_dim,
    train_ratio,
    val_ratio,
    data_path,
    adj_path,
    target_strategy,
    few_shot=1,
    node_shuffle_seed=None,
    seed=None,
):
    dataprovider = data_dict[dataset](data_path, adj_path, dataset, node_shuffle_seed)

    train_set, val_set, test_set = dataprovider.getdataset(
        sample_len=sample_len,
        output_len=output_len,
        window_size=window_size,
        input_dim=input_dim,
        output_dim=output_dim,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        target_strategy=target_strategy,
        few_shot=few_shot,
    )

    train_loader = data_loader(train_set, batch_size=batch_size, seed=seed)
    val_loader = data_loader(val_set, batch_size=batch_size, seed=seed)
    test_loader = data_loader(test_set, batch_size=batch_size, shuffle=False, drop_last=False, seed=seed)

    scaler = dataprovider.scaler
    node_num, features = dataprovider.node_num, dataprovider.features
    adj_mx, distance_mx = dataprovider.getadj()

    return train_loader, val_loader, test_loader, scaler, node_num, features, adj_mx, distance_mx
