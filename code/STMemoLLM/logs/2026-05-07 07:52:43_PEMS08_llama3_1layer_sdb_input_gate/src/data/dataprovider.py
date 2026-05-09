import os
import pickle
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.utils.data

from data.scaler import MinMaxScaler, StandardScaler
from utils.utils import get_adjacency_matrix, get_block_mask, get_randmask


def generate_sample_by_sliding_window(data, sample_len, step=1):
    sample = []

    for i in range(0, data.shape[0] - sample_len, step):
        sample.append(torch.unsqueeze(data[i:i + sample_len], 0))

    if (data.shape[0] - sample_len) % step != 0:
        sample.append(torch.unsqueeze(data[-sample_len:], 0))

    if not sample:
        raise ValueError(
            f"cannot create sliding windows: sequence length={data.shape[0]}, window={sample_len}, step={step}"
        )

    sample = torch.concat(sample, dim=0)
    return sample


class BasicDataset(torch.utils.data.Dataset):
    history: torch.Tensor
    target: torch.Tensor
    timestamp: torch.Tensor
    cond_mask: torch.Tensor
    ob_mask: torch.Tensor

    def __init__(self, history, target, timestamp, cond_mask, ob_mask, training=False) -> None:
        self.history = history
        self.target = target
        self.timestamp = timestamp
        self.cond_mask = cond_mask
        self.ob_mask = ob_mask
        self.training = training

    def __len__(self):
        return self.history.shape[0]

    def __getitem__(self, index):
        return (
            self.history[index],
            self.target[index],
            self.timestamp[index],
            self.cond_mask[index],
            self.ob_mask[index],
        )


class DataProvider:
    node_num: int
    features: int
    data: torch.Tensor
    timestamp: torch.Tensor
    mask: torch.Tensor
    mask_eval: torch.Tensor

    def __init__(self, data_path, adj_path, dataset, node_shuffle_seed=None) -> None:
        self.dataset = dataset

        (
            self.data,
            self.node_num,
            self.features,
            self.adj_mx,
            self.distance_mx,
            self.timestamp,
            self.mask,
            self.mask_eval,
        ) = self.read_data(data_path, adj_path)

        if node_shuffle_seed is not None:
            rdm = np.random.RandomState(node_shuffle_seed)
            idx = np.arange(self.node_num)
            rdm.shuffle(idx)
            idx_t = torch.from_numpy(idx)
            self.data = self.data[:, idx_t, :]
            self.mask = self.mask[:, idx_t, :]
            self.mask_eval = self.mask_eval[:, idx_t, :]
            self.adj_mx = self.adj_mx[idx][:, idx]
            self.distance_mx = self.distance_mx[idx][:, idx]

    def getdataset(
        self,
        sample_len,
        output_len,
        window_size,
        input_dim,
        output_dim,
        train_ratio,
        val_ratio,
        target_strategy,
        few_shot=1,
    ):
        self.data = self.data.float().cuda()
        self.timestamp = self.timestamp.cuda()
        self.mask = self.mask.float().cuda()
        self.mask_eval = self.mask_eval.float().cuda()

        all_len = self.data.shape[0]
        train_len = int(all_len * train_ratio)
        val_len = int(all_len * val_ratio)

        train_range = [0, int(train_len * few_shot)]
        val_range = [train_len, train_len + val_len]
        test_range = [train_len + val_len, all_len]

        scaler_mask = self.mask[train_range[0]:train_range[1]] != 0
        scaler_data = self.data[train_range[0]:train_range[1]]
        self.scaler = build_standard_scaler(scaler_data, scaler_mask)

        train_dataset = make_sliding_dataset(
            data=self.data[train_range[0]:train_range[1]],
            timestamp=self.timestamp[train_range[0]:train_range[1]],
            mask=self.mask[train_range[0]:train_range[1]],
            mask_eval=self.mask_eval[train_range[0]:train_range[1]],
            sample_len=sample_len,
            output_len=output_len,
            window_size=window_size,
            input_dim=input_dim,
            output_dim=output_dim,
            scaler=self.scaler,
            target_strategy=target_strategy,
            training=True,
        )

        val_dataset = make_sliding_dataset(
            data=self.data[val_range[0]:val_range[1]],
            timestamp=self.timestamp[val_range[0]:val_range[1]],
            mask=self.mask[val_range[0]:val_range[1]],
            mask_eval=self.mask_eval[val_range[0]:val_range[1]],
            sample_len=sample_len,
            output_len=output_len,
            window_size=window_size,
            input_dim=input_dim,
            output_dim=output_dim,
            scaler=self.scaler,
            target_strategy=target_strategy,
            training=False,
        )

        test_dataset = make_sliding_dataset(
            data=self.data[test_range[0]:test_range[1]],
            timestamp=self.timestamp[test_range[0]:test_range[1]],
            mask=self.mask[test_range[0]:test_range[1]],
            mask_eval=self.mask_eval[test_range[0]:test_range[1]],
            sample_len=sample_len,
            output_len=output_len,
            window_size=window_size,
            input_dim=input_dim,
            output_dim=output_dim,
            scaler=self.scaler,
            target_strategy=target_strategy,
            training=False,
        )

        return train_dataset, val_dataset, test_dataset

    def getadj(self):
        return self.adj_mx, self.distance_mx

    def getscalerclass(self):
        return StandardScaler


def select_first_feature_np(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim == 2:
        array = array[..., None]
    elif array.ndim >= 3 and array.shape[-1] > 1:
        array = array[..., :1]
    return array



def timestamps_from_index(index) -> torch.Tensor:
    dt_index = pd.DatetimeIndex(index)
    timestamp = np.stack(
        [
            dt_index.month.to_numpy(),
            dt_index.day.to_numpy(),
            dt_index.weekday.to_numpy(),
            dt_index.hour.to_numpy(),
            dt_index.minute.to_numpy(),
        ],
        axis=-1,
    )
    return torch.tensor(timestamp)



def generatetimestamp(start, periods, freq):
    time = pd.date_range(start=start, periods=periods, freq=freq)
    return timestamps_from_index(time)



def build_window_timestamps(num_samples: int, window_size: int, start: str, freq: str, offset_steps: int = 0):
    delta = pd.to_timedelta(freq)
    start_ts = pd.Timestamp(start) + offset_steps * delta
    raw_timestamp = generatetimestamp(start=start_ts, periods=num_samples + window_size, freq=freq)
    return generate_sample_by_sliding_window(raw_timestamp, sample_len=window_size)



def ensure_self_loops(adj_mx: np.ndarray) -> np.ndarray:
    adj_mx = np.asarray(adj_mx, dtype=np.float32)
    adj_mx = np.nan_to_num(adj_mx, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(adj_mx, 1.0)
    return adj_mx



def build_standard_scaler(data: torch.Tensor, mask: torch.Tensor) -> StandardScaler:
    dim = data.shape[-1]
    mean = []
    std = []
    for i in range(dim):
        valid = data[..., i:i + 1][mask[..., i:i + 1]]
        if valid.numel() == 0:
            mean_i = torch.tensor(0.0, device=data.device)
            std_i = torch.tensor(1.0, device=data.device)
        else:
            mean_i = valid.mean()
            std_i = valid.std()
            if torch.isnan(std_i) or float(std_i.item()) < 1e-6:
                std_i = torch.tensor(1.0, device=data.device)
        mean.append(mean_i)
        std.append(std_i)
    return StandardScaler(mean, std)



def make_sliding_dataset(
    data: torch.Tensor,
    timestamp: torch.Tensor,
    mask: torch.Tensor,
    mask_eval: torch.Tensor,
    sample_len: int,
    output_len: int,
    window_size: int,
    input_dim: int,
    output_dim: int,
    scaler: StandardScaler,
    target_strategy: str,
    training: bool,
) -> BasicDataset:
    sample = generate_sample_by_sliding_window(data, sample_len=window_size)
    x = sample[:, :sample_len, ...][..., :input_dim]
    y = sample[:, -output_len:, ...][..., :output_dim]
    x = scaler.transform(x)
    te = generate_sample_by_sliding_window(timestamp, sample_len=window_size)

    if training:
        ob_mask = generate_sample_by_sliding_window(mask, sample_len=window_size)[..., :input_dim]
        hist_mask = ob_mask[:, :sample_len]
        if target_strategy == 'random':
            cond_mask = get_randmask(hist_mask, 0, 1).cuda()[..., :input_dim]
        else:
            train_len = hist_mask.shape[0]
            cond_mask = torch.concat(
                [
                    get_block_mask(hist_mask[i].cpu(), target_strategy='hybrid', min_seq=3, max_seq=12)
                    .cuda()
                    .unsqueeze(0)
                    for i in range(train_len)
                ]
            )[..., :input_dim]
    else:
        ob_mask = generate_sample_by_sliding_window(mask_eval, sample_len=window_size)[..., :input_dim]
        cond_mask = generate_sample_by_sliding_window(mask, sample_len=window_size)[:, :sample_len][..., :input_dim]

    return BasicDataset(history=x, target=y, timestamp=te, cond_mask=cond_mask, ob_mask=ob_mask, training=training)



def load_graph_matrix(adj_path: Optional[str], node_num: int, id_filename: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, Optional[list[str]]]:
    if adj_path is None:
        adj_mx = np.ones((node_num, node_num), dtype=np.float32)
        return adj_mx, adj_mx.copy(), None

    if adj_path.endswith('.pkl'):
        with open(adj_path, 'rb') as f:
            obj = pickle.load(f, encoding='latin1')

        node_ids = None
        if isinstance(obj, (list, tuple)):
            if len(obj) >= 3 and isinstance(obj[0], (list, tuple, np.ndarray)):
                node_ids = [str(x) for x in obj[0]]
                adj_mx = np.asarray(obj[2], dtype=np.float32)
            else:
                adj_mx = np.asarray(obj[-1], dtype=np.float32)
        else:
            adj_mx = np.asarray(obj, dtype=np.float32)

        adj_mx = ensure_self_loops(adj_mx)
        if adj_mx.shape[0] != node_num or adj_mx.shape[1] != node_num:
            raise ValueError(
                f"adjacency shape mismatch: expected ({node_num}, {node_num}), got {adj_mx.shape} from {adj_path}"
            )
        return adj_mx, adj_mx.copy(), node_ids

    adj_mx, distance_mx = get_adjacency_matrix(adj_path, node_num, id_filename)
    adj_mx = ensure_self_loops(adj_mx)
    return adj_mx, distance_mx, None



timestampfun = {
    'PEMS08': lambda T: generatetimestamp(start='2016-07-01 00:00:00', periods=T, freq='5min'),
    'PEMS07': lambda T: generatetimestamp(start='2017-05-01 00:00:00', periods=T, freq='5min'),
    'PEMS04': lambda T: generatetimestamp(start='2018-01-01 00:00:00', periods=T, freq='5min'),
    'PEMS03': lambda T: generatetimestamp(start='2018-09-01 00:00:00', periods=T, freq='5min'),
    'NYCTAXI': lambda T: generatetimestamp(start='2016-04-01 00:00:00', periods=T, freq='30min'),
    'CHIBIKE': lambda T: generatetimestamp(start='2016-04-01 00:00:00', periods=T, freq='30min'),
}

presplit_timestamp_cfg = {
    'TAXIPICK': ('2016-04-01 00:00:00', '30min'),
    'TAXIDROP': ('2016-04-01 00:00:00', '30min'),
    'BIKEPICK': ('2016-04-01 00:00:00', '30min'),
    'BIKEDROP': ('2016-04-01 00:00:00', '30min'),
}


class PEMSFLOWProvider(DataProvider):
    def read_data(self, data_path, adj_path=None) -> None:
        data_np = select_first_feature_np(np.load(data_path)['data']).astype(np.float32)
        data = torch.from_numpy(data_np)

        T, node_num, features = data.shape
        id_filename = adj_path.replace('csv', 'txt') if 'PEMS03' in self.dataset else None
        adj_mx, distance_mx, _ = load_graph_matrix(adj_path, node_num, id_filename)
        timestamp = timestampfun[self.dataset[:6]](T)

        mask = torch.ones_like(data)
        return data, node_num, features, adj_mx, distance_mx, timestamp, mask, mask.clone()


class PEMSMISSINGProvider(DataProvider):
    def read_data(self, data_path, adj_path=None) -> None:
        dir_name = os.path.dirname(data_path)
        file_name = os.path.basename(data_path)

        true_datapath = os.path.join(dir_name, file_name.replace('miss', 'true'))
        miss_datapath = os.path.join(dir_name, file_name.replace('true', 'miss'))

        miss_data = np.load(miss_datapath)
        mask_np = select_first_feature_np(miss_data['mask']).astype(np.int64)
        data_np = select_first_feature_np(np.load(true_datapath)['data']).astype(np.float32)
        data_np[np.isnan(data_np)] = 0

        mask = torch.from_numpy(mask_np)
        data = torch.from_numpy(data_np)

        T, node_num, features = data.shape
        adj_mx, distance_mx, _ = load_graph_matrix(adj_path, node_num)
        timestamp = timestampfun[self.dataset[:6]](T)

        return data, node_num, features, adj_mx, distance_mx, timestamp, mask, torch.ones_like(data)


class NYCTAXIProvider(DataProvider):
    def read_data(self, data_path, adj_path=None) -> None:
        data_np = select_first_feature_np(np.load(data_path)['data']).astype(np.float32)
        data_np = np.transpose(data_np, (1, 0, 2))
        data = torch.from_numpy(data_np)

        T, node_num, features = data.shape
        adj_mx, distance_mx, _ = load_graph_matrix(adj_path, node_num)
        timestamp = timestampfun[self.dataset](T)
        mask = torch.ones_like(data)

        return data, node_num, features, adj_mx, distance_mx, timestamp, mask, mask.clone()


class UrbanContinuousProvider(DataProvider):
    def read_data(self, data_path, adj_path=None) -> None:
        graph_adj, graph_distance, node_ids = load_graph_matrix(adj_path, node_num=pd.read_hdf(data_path).shape[1])
        df = pd.read_hdf(data_path)

        if node_ids is not None:
            col_lookup = {str(col): col for col in df.columns}
            missing = [node_id for node_id in node_ids if node_id not in col_lookup]
            if missing:
                raise ValueError(f"missing columns for graph nodes in {data_path}: {missing[:5]}")
            df = df.loc[:, [col_lookup[node_id] for node_id in node_ids]]

        values = df.to_numpy(dtype=np.float32)
        mask_np = (~np.isnan(values)).astype(np.int64)
        values = np.nan_to_num(values, nan=0.0)
        data = torch.from_numpy(values[..., None])
        mask = torch.from_numpy(mask_np[..., None])
        timestamp = timestamps_from_index(df.index)

        T, node_num, features = data.shape
        if graph_adj.shape[0] != node_num:
            raise ValueError(
                f"adjacency/data node mismatch for {self.dataset}: graph {graph_adj.shape[0]} vs data {node_num}"
            )

        return data, node_num, features, graph_adj, graph_distance, timestamp, mask, mask.clone()


class UrbanNPZSplitProvider(DataProvider):
    def __init__(self, data_path, adj_path, dataset, node_shuffle_seed=None) -> None:
        self.dataset = dataset
        self.root_dir = data_path if os.path.isdir(data_path) else os.path.dirname(data_path)
        if adj_path is None:
            root_adj = os.path.join(self.root_dir, 'adj_mx.pkl')
            sibling_drop_adj = os.path.join(
                os.path.dirname(self.root_dir),
                os.path.basename(self.root_dir).replace('_pick', '_drop'),
                'adj_mx.pkl',
            )
            legacy_adj = os.path.join(os.path.dirname(self.root_dir), 'taxi_drop', 'adj_mx.pkl')
            adj_path = next((p for p in (root_adj, sibling_drop_adj, legacy_adj) if os.path.exists(p)), None)

        self.train_x, self.train_y = self._read_split(os.path.join(self.root_dir, 'train.npz'))
        self.val_x, self.val_y = self._read_split(os.path.join(self.root_dir, 'val.npz'))
        self.test_x, self.test_y = self._read_split(os.path.join(self.root_dir, 'test.npz'))

        self.node_num = int(self.train_x.shape[2])
        self.features = int(self.train_x.shape[3])
        self.adj_mx, self.distance_mx, _ = load_graph_matrix(adj_path, self.node_num)

        if node_shuffle_seed is not None:
            rdm = np.random.RandomState(node_shuffle_seed)
            idx = np.arange(self.node_num)
            rdm.shuffle(idx)
            idx_t = torch.from_numpy(idx)
            self.train_x = self.train_x[:, :, idx_t, :]
            self.train_y = self.train_y[:, :, idx_t, :]
            self.val_x = self.val_x[:, :, idx_t, :]
            self.val_y = self.val_y[:, :, idx_t, :]
            self.test_x = self.test_x[:, :, idx_t, :]
            self.test_y = self.test_y[:, :, idx_t, :]
            self.adj_mx = self.adj_mx[idx][:, idx]
            self.distance_mx = self.distance_mx[idx][:, idx]

    def _read_split(self, npz_path: str):
        array = np.load(npz_path)
        x = torch.from_numpy(select_first_feature_np(array['x']).astype(np.float32))
        y = torch.from_numpy(select_first_feature_np(array['y']).astype(np.float32))
        return x, y

    def getdataset(
        self,
        sample_len,
        output_len,
        window_size,
        input_dim,
        output_dim,
        train_ratio,
        val_ratio,
        target_strategy,
        few_shot=1,
    ):
        del train_ratio, val_ratio

        train_keep = max(1, int(self.train_x.shape[0] * few_shot))

        train_x = self.train_x[:train_keep].float().cuda()[..., :input_dim]
        train_y = self.train_y[:train_keep].float().cuda()[..., :output_dim]
        val_x = self.val_x.float().cuda()[..., :input_dim]
        val_y = self.val_y.float().cuda()[..., :output_dim]
        test_x = self.test_x.float().cuda()[..., :input_dim]
        test_y = self.test_y.float().cuda()[..., :output_dim]

        self.scaler = build_standard_scaler(train_x, torch.ones_like(train_x, dtype=torch.bool))

        train_x = self.scaler.transform(train_x)
        val_x = self.scaler.transform(val_x)
        test_x = self.scaler.transform(test_x)

        start, freq = presplit_timestamp_cfg[self.dataset]
        train_te = build_window_timestamps(train_x.shape[0], window_size, start, freq, offset_steps=0).cuda()
        val_te = build_window_timestamps(val_x.shape[0], window_size, start, freq, offset_steps=self.train_x.shape[0]).cuda()
        test_te = build_window_timestamps(
            test_x.shape[0],
            window_size,
            start,
            freq,
            offset_steps=self.train_x.shape[0] + self.val_x.shape[0],
        ).cuda()

        train_hist_mask = torch.ones_like(train_x)
        train_future_mask = torch.ones_like(train_y)
        train_ob_mask = torch.concat((train_hist_mask, train_future_mask), dim=1)
        if target_strategy == 'random':
            train_cond_mask = get_randmask(train_hist_mask, 0, 1).cuda()[..., :input_dim]
        else:
            train_len = train_hist_mask.shape[0]
            train_cond_mask = torch.concat(
                [
                    get_block_mask(train_hist_mask[i].cpu(), target_strategy='hybrid', min_seq=3, max_seq=12)
                    .cuda()
                    .unsqueeze(0)
                    for i in range(train_len)
                ]
            )[..., :input_dim]

        val_cond_mask = torch.ones_like(val_x)
        val_ob_mask = torch.concat((torch.ones_like(val_x), torch.ones_like(val_y)), dim=1)
        test_cond_mask = torch.ones_like(test_x)
        test_ob_mask = torch.concat((torch.ones_like(test_x), torch.ones_like(test_y)), dim=1)

        train_dataset = BasicDataset(train_x, train_y, train_te, train_cond_mask, train_ob_mask, training=True)
        val_dataset = BasicDataset(val_x, val_y, val_te, val_cond_mask, val_ob_mask)
        test_dataset = BasicDataset(test_x, test_y, test_te, test_cond_mask, test_ob_mask)
        return train_dataset, val_dataset, test_dataset
