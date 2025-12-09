import os
import glob
import logging
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xarray as xr
from collections import Counter
from torch.utils.data import Dataset
from fanjiang.builder import DATASETS
from .data_util import make_seq
import time
__all__ = ["ERA5", "MixERA5", "NewERA5", "InterpERA5", "HYCOM", "HYCOM_parted", "HYCOM_VAE", "Glory12_MixAir", "Ocean_super"]

@DATASETS.register()
class ERA5(Dataset):
    def __init__(
        self,
        era5_name,
        hist_frames,
        fcst_frames,
        start_frames=0,
        step_factor=1,
        resolution=6,
        interval=1,
        training=True,
        input_dir="",
        datetimes=["19790101", "20151231"],
    ):
        self.dataset = xr.open_zarr(era5_name, consolidated=True)

        self.start_frames = start_frames
        self.step_factor = step_factor
        self.hist_frames = hist_frames
        self.fcst_frames = fcst_frames
        self.resolution = resolution

        self.interval = interval
        self.training = training
        self.input_dir = input_dir

        if self.training:
            self.fcst_frames += start_frames

        times = self.dataset.time.values
        start_time = pd.to_datetime(datetimes[0])
        end_time = pd.to_datetime(datetimes[1])
        self.times = np.array([t for t in times if (t >= start_time and t <= end_time)])
   
        self.max_frames = self.fcst_frames if self.training else max(self.fcst_frames)
        t1 = self.hist_frames * self.step_factor - 1
        t2 = self.max_frames * self.step_factor
        self.init_times = self.times[slice(t1, -t2)]
        self.num_data = len(self.init_times[::interval])

        self.logger = logging.getLogger(__name__)
        stage = "train" if self.training else "test"
        self.logger.info(
            f"{stage}_init_times: {self.init_times[0]} ~ {self.init_times[-1]} = {self.num_data}"
        )

    def __len__(self):
        return self.num_data

    def _rand_another(self):
        return np.random.randint(self.num_data)

    def __getitem__(self, idx):
        while True:
            data = self.prepare_data(idx)

            if self.training and data is None:
                idx = self._rand_another()
                continue

            return data

    def consecutive(self, times):
        if not self.training:
            return True
        times = np.array([pd.to_datetime(t) for t in times])
        diff = times[1:] - times[:-1]
        mask = diff != pd.Timedelta(hours=self.step_factor * self.resolution)
        return mask.sum() == 0

    def prepare_data(self, idx):
        ind = idx * self.interval

        hist_frames = self.hist_frames * self.step_factor
        fcst_frames = self.max_frames * self.step_factor

        inds = np.arange(ind, ind + hist_frames + fcst_frames)
        lft_inds = inds[:hist_frames][:: self.step_factor]
        rht_inds = inds[hist_frames:][:: self.step_factor]

        if self.training:
            rht_inds = rht_inds[self.start_frames:]
        else:
            rht_inds = rht_inds[self.fcst_frames - 1]

        inds = np.concatenate([lft_inds, rht_inds])
        times = self.times[inds]
        init_time = pd.to_datetime(times[self.hist_frames - 1])

        if not self.consecutive(self.times[rht_inds]):
            self.logger.info(f"The sequence from {init_time} is not consecutive")
            return None

        imgs = torch.from_numpy(self.dataset.sel(time=times).data.values)
        imgs = torch.nan_to_num(imgs)
        inputs = imgs[: self.hist_frames]
        targets = imgs[self.hist_frames :]

        data = dict(
            times=init_time,
            inputs=inputs,
            targets=targets,
        )

        if self.input_dir:
            input_name = os.path.join(
                self.input_dir, init_time.strftime("%Y%m%d-%H.pt")
            )
            assert os.path.exists(input_name), input_name

            try:
                data["inputs"] = torch.load(input_name)
            except:
                self.logger(f"load {input_name} failed !!!")
                return None

        return data

@DATASETS.register()
class HRES2ERA5(ERA5):
    def __init__(self, hres_name, prob=0.5, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prob = prob
        self.hres = xr.open_zarr(hres_name, consolidated=True)

    def __getitem__(self, idx):
        data = super().__getitem__(idx)
        init_time = data["times"]

        if init_time in self.hres.time and np.random.rand() >= self.prob:
            inputs = torch.from_numpy(self.hres.sel(time=init_time).x.values)

            if inputs.shape[-2:] != data["inputs"].shape[-2:]:
                inputs = F.interpolate(
                    inputs.float(),
                    size=(720, 1440),
                    mode="bilinear",
                    align_corners=False,
                ).half()
            data["inputs"] = inputs

        return data

@DATASETS.register()
class NewERA5(Dataset):
    def __init__(
        self,
        data_name,
        hist_frames,
        fcst_frames,
        start_frames=0,
        freq=6,
        interval=1,
        drop_hline=0,
        size_divisor=1,
        training=True,
        inference_only=False,
        image_size=None,
        sample_dates=[],
        cache_dir="",
        data_extra_name=None,
        years=('19790101', '20161231'),
        remove_channels=[],
        extra_info=[],
    ):  
        if isinstance(fcst_frames, int):
            fcst_frames = np.arange(fcst_frames) + 1
            
        if training:
            fcst_frames += start_frames
        
        total_frames = hist_frames + max(fcst_frames)

        self.freq = freq
        self.start_frames = start_frames
        self.hist_frames = hist_frames
        self.fcst_frames = fcst_frames
        self.total_frames = total_frames
        self.drop_hline = drop_hline   
        self.size_divisor = size_divisor     
        self.interval = interval
        self.training = training
        self.cache_dir = cache_dir
        self.image_size = image_size
        self.inference_only = inference_only
        self.extra_info = extra_info

        ds = xr.open_zarr(data_name, consolidated=True)
        if data_extra_name is not None:
            if 'issrd' in data_extra_name:
                ds_extra = xr.open_zarr(data_extra_name, consolidated=True).transpose('time', 'channel', 'lat', 'lon').rename({'issrd': 'data'})
                ds = xr.concat([ds, ds_extra], dim="channel")
            else:
                ds_extra = xr.open_zarr(data_extra_name, consolidated=True)
                # sel common times
                times = np.intersect1d(ds.time, ds_extra.time)
                ds_extra = ds_extra.sel(time=times)
                ds = ds.sel(time=times)
                # check latlon
                assert len(ds_extra.lat) == len(ds.lat) and len(ds_extra.lon) == len(ds.lon)
                ds_extra = ds_extra.assign_coords(lat=ds.lat, lon=ds.lon)
                # concat ds_extra.channel.values
                ds = xr.concat([ds, ds_extra], dim="channel")

        if remove_channels != []:
            all_channel_name = list(ds.channel.data)
            for c in remove_channels:
                all_channel_name.remove(c)
            ds = ds.sel(channel=all_channel_name)

        ds = ds.sel(time=slice(*years))
        hit_time = [t for t in pd.to_datetime(ds.time) if t.hour % freq == 0]

        self.ds = ds.sel(time=hit_time)
        
        times = self.ds.time.data

        self.inds = make_seq(
            self.ds, total_frames, 
            freq=freq, interval=interval, 
        )

        self.time_to_id = {times[i+hist_frames-1]: i for i in self.inds}
        self.id_to_time = {i: times[i+hist_frames-1] for i in self.inds}
        self.update_index(sample_dates)
        self.init_times = [self.id_to_time[i] for i in self.inds]
        # self.plot_times = [pd.to_datetime(t) for t in self.init_times[:4]]
        
        # load data for dlrtm
        # if 'dlrtm' in self.extra_info:
            # 17-18 years
            # self.rtm_mean = xr.open_dataset('/cpfs01/projects-HDD/cfff-4a8d9af84f66_HDD/public/huangqiusheng/datasets/dlrtm_infos/mean.nc')
            # self.rtm_std = xr.open_dataset('/cpfs01/projects-HDD/cfff-4a8d9af84f66_HDD/public/huangqiusheng/datasets/dlrtm_infos/std.nc')
            # heights = np.asarray([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000])
            # self.pressure = np.broadcast_to(heights[np.newaxis, :, np.newaxis, np.newaxis],
            #                             (len(self.timestamps), len(heights), 721, 1440))
            # TODO height should be same as the level in the data

        self.logger = logging.getLogger(__name__)
        stage = "train" if self.training else "test"
        self.logger.info(f"{stage}_times: {self.init_times[0]} ~ {self.init_times[-1]} = {len(self)}")

    def update_index(self, sample_dates=[]):
        if len(sample_dates) > 0:
            inds = []
            for t in sample_dates:
                if t in self.time_to_id:
                    inds.append(self.time_to_id[t])
            self.inds = inds
        
    def __len__(self):
        N = len(self.inds)
        if not self.training:
            N = N // self.size_divisor * self.size_divisor
        return N

    def _rand_another(self):
        return np.random.randint(len(self))

    def __getitem__(self, idx, input_only=False):
        while True:
            data = self.prepare_data(idx, input_only=input_only)

            if data is None: #self.training and 
                idx = self._rand_another()
                continue

            return data

    def prepare_data(self, i, input_only=False):
        idx = self.inds[i] # 22519
        inds = np.arange(idx, idx + self.total_frames)
        init_time = pd.to_datetime(self.id_to_time[idx])
        # delete
        # if init_time.hour != 0 and init_time.hour != 12:
        #     return None

        lft_inds = inds[:self.hist_frames]
        rht_inds = inds[self.hist_frames:]

        if input_only or self.inference_only:
            inputs = torch.from_numpy(self.ds.isel(time=lft_inds).data.values)
            # inputs = torch.nan_to_num(inputs)
            if self.drop_hline > 0:
                inputs = inputs[:, :, :-self.drop_hline]

            data = dict(
                times_init=init_time,
                inputs=inputs,
            )            
            return data

        if self.training:
            rht_inds = rht_inds[self.start_frames:]
        else:
            rht_inds = rht_inds[self.fcst_frames - 1]
        
        inds = np.concatenate([lft_inds, rht_inds])
        imgs = torch.from_numpy(self.ds.isel(time=inds).data.values)

        if self.drop_hline > 0:
            imgs = imgs[:, :, :-self.drop_hline]

        if self.image_size is not None:
            imgs = F.interpolate(
                imgs.float(), 
                size=tuple(self.image_size), 
                mode='bilinear', 
                align_corners=False
            ).type_as(imgs)

        inputs = imgs[:self.hist_frames]
        targets = imgs[self.hist_frames:]   
        target_time = [init_time + pd.Timedelta(hours=(t) * self.freq) for t in range(1, 1+self.total_frames-self.hist_frames)]
        data = dict(
            times_init=init_time,
            times_target=target_time,
            inputs=inputs,
            targets=targets,
        )
        if self.extra_info!=[]:
            for info_ in self.extra_info:
                if info_ == 'dlrtm':
                    # take index of sp
                    name_list = self.ds.channel.data.tolist()
                    data['name_list'] = name_list

        if self.cache_dir:
            file_name = os.path.join(self.cache_dir, init_time.strftime("%Y%m%d-%H.pt"))
            # input_dir = os.path.join(self.cache_dir, init_time.strftime("%Y%m%d-%H"))
            # file_name = random.choice(glob.glob(input_dir + f"/*.pt"))
            assert os.path.exists(file_name), file_name
            try:
                data["inputs"] = torch.load(file_name)
            except:
                self.logger(f"load {input_name} failed !!!")
                return None

        return data

@DATASETS.register()
class HYCOM(Dataset):
    def __init__(
        self,
        data_name,
        hist_frames,
        fcst_frames,
        out_frames,
        start_frames=0,
        freq=6,
        interval=1,
        drop_hline=0,
        size_divisor=1,
        training=True,
        inference_only=False,
        image_size=None,
        sample_dates=[],
        cache_dir="",
        data_extra_name=None,
        years=('19790101', '20161231'),
        remove_channels=[],
        extra_info=[],
        coder_pretrain=False,
        out_chans=None,
        data_part_name=None,
        data_splited=False,
        data_air_name=None,
    ):  
        if isinstance(fcst_frames, int):
            fcst_frames = 1 + np.arange(fcst_frames)
            
        if training:
            fcst_frames += start_frames
        
        total_frames = hist_frames + (max(fcst_frames) if not coder_pretrain else 0)

        self.freq = freq
        self.start_frames = start_frames
        self.hist_frames = hist_frames
        self.fcst_frames = fcst_frames
        self.total_frames = total_frames
        self.drop_hline = drop_hline   
        self.size_divisor = size_divisor     
        self.interval = interval
        self.training = training
        self.cache_dir = cache_dir
        self.image_size = image_size
        self.inference_only = inference_only
        self.extra_info = extra_info
        self.coder_pretrain = coder_pretrain
        self.out_chans = out_chans
        self.out_frames = out_frames
        self.data_splited = data_splited
        self.data_part_name = data_part_name

        ds = xr.open_zarr(data_name, consolidated=True)
        self.ds_air = None
        if data_air_name is not None:
            ds_air = xr.open_zarr(data_air_name, consolidated=True)
            times = np.intersect1d(ds.time, ds_air.time)
            self.ds_air = ds_air.sel(time=times)
        if data_extra_name is not None:
            if 'issrd' in data_extra_name:
                ds_extra = xr.open_zarr(data_extra_name, consolidated=True).transpose('time', 'channel', 'lat', 'lon').rename({'issrd': 'data'})
                ds = xr.concat([ds, ds_extra], dim="channel")
            else:
                ds_extra = xr.open_zarr(data_extra_name, consolidated=True)
                # sel common times
                times = np.intersect1d(ds.time, ds_extra.time)
                ds_extra = ds_extra.sel(time=times)
                ds = ds.sel(time=times)
                # check latlon
                assert len(ds_extra.lat) == len(ds.lat) and len(ds_extra.lon) == len(ds.lon)
                ds_extra = ds_extra.assign_coords(lat=ds.lat, lon=ds.lon)
                # concat ds_extra.channel.values
                ds = xr.concat([ds, ds_extra], dim="channel")

        if remove_channels != []:
            all_channel_name = list(ds.channel.data)
            for c in remove_channels:
                all_channel_name.remove(c)
            ds = ds.sel(channel=all_channel_name)

        ds = ds.sel(time=slice(*years))
        ds = ds.drop_duplicates(dim='time') # 删除重复时间点
        if freq==24 and pd.to_datetime(ds.time[0].values).hour==12:
            freq_ = 12
        else:
            freq_ = freq
        hit_time_ = [t for t in ds.time.values if pd.to_datetime(t).hour % freq_ == 0]
        counter = Counter(hit_time_)
        # 只保留出现一次的元素
        hit_time = [t for t in hit_time_ if counter[t] == 1]
        print('Remove the repeat time: ', len(hit_time_) - len(hit_time))

        self.ds = ds.sel(time=hit_time)
        
        times = self.ds.time.data

        self.inds = make_seq(
            self.ds, total_frames, 
            freq=freq, interval=interval, 
        )

        self.time_to_id = {times[i+hist_frames-1]: i for i in self.inds}
        self.id_to_time = {i: times[i+hist_frames-1] for i in self.inds}
        self.update_index(sample_dates)
        self.init_times = [self.id_to_time[i] for i in self.inds]
        
        if self.data_splited:
            self.ds_parted = []
            for p_n in range(9):
                cur_p = xr.open_zarr(os.path.join(self.data_part_name, 'region_'+str(p_n)), consolidated=True).drop_duplicates(dim='time').sel(time=hit_time)
                self.ds_parted.append(cur_p)
            

        self.logger = logging.getLogger(__name__)
        stage = "train" if self.training else "test"
        self.logger.info(f"{stage}_times: {self.init_times[0]} ~ {self.init_times[-1]} = {len(self)}")

    def update_index(self, sample_dates=[]):
        if len(sample_dates) > 0:
            inds = []
            for t in sample_dates:
                if t in self.time_to_id:
                    inds.append(self.time_to_id[t])
            self.inds = inds
        
    def __len__(self):
        N = len(self.inds)
        if not self.training:
            N = N // self.size_divisor * self.size_divisor
        return N

    def _rand_another(self):
        return np.random.randint(len(self))

    def __getitem__(self, idx, input_only=False, p_i=None):
        while True:
            if p_i is not None:
                data = self.prepare_data(idx, p_i=p_i, input_only=input_only)
            else:
                data = self.prepare_data(idx, input_only=input_only)

            if self.training and data is None:
                idx = self._rand_another()
                continue
            if self.ds_air is not None:
                init_time = data["times_init"]
                t1 = init_time - pd.Timedelta(hours=(self.hist_frames-1)*self.freq)
                t2 = init_time
                times = pd.date_range(t1, t2, freq=str(self.freq)+'h')
                inputs_air = torch.from_numpy(self.ds_air.sel(time=times).data.values)
                data['inputs_air'] = torch.nan_to_num(inputs_air)[:,:,:-1]
                # target
                ff = self.fcst_frames[-1] if isinstance(self.fcst_frames, np.ndarray) else self.fcst_frames
                t1 = init_time + pd.Timedelta(hours=self.freq)
                t2 = init_time + pd.Timedelta(hours=(ff) * self.freq)
                times = pd.date_range(t1, t2, freq=str(self.freq)+'h')
                try:
                    target = torch.from_numpy(self.ds_air.sel(time=times).data.values)
                except:
                    print(times)
                target = torch.nan_to_num(target)[:,:,:-1]
                data["targets_air"] = target

            return data

    def prepare_data(self, i, input_only=False):
        idx = self.inds[i] # 22519
        inds = np.arange(idx, idx + self.total_frames)
        init_time = pd.to_datetime(self.id_to_time[idx])

        lft_inds = inds[:self.hist_frames]
        rht_inds = inds[self.hist_frames:] if len(inds)!=1 else inds

        if input_only or self.inference_only:
            inputs = torch.from_numpy(self.ds.isel(time=lft_inds).data.values)
            # inputs = torch.nan_to_num(inputs)
            if self.drop_hline > 0:
                inputs = inputs[:, :, :-self.drop_hline]

            data = dict(
                times_init=init_time,
                inputs=inputs,
            )            
            return data

        if self.training:
            rht_inds = rht_inds[self.start_frames:] if len(rht_inds)!=1 else rht_inds
        else:
            rht_inds = rht_inds[self.fcst_frames - 1] if len(rht_inds)!=1 else rht_inds
        
        inds = np.concatenate([lft_inds, rht_inds])
        if self.out_chans is not None:
            inputs = torch.from_numpy(self.ds.isel(time=inds).isel(time=slice(0, self.hist_frames)).data.values)
            targets = torch.from_numpy(self.ds.isel(time=inds).isel(time=slice(self.hist_frames, self.total_frames)).isel(channel=slice(0, self.out_chans)).data.values)

            if self.drop_hline > 0:
                inputs = inputs[:, :, :-self.drop_hline]
                targets = targets[:, :, :-self.drop_hline]
            if self.image_size is not None:
                inputs = F.interpolate(
                    inputs.float(), 
                    size=tuple(self.image_size), 
                    mode='bilinear', 
                    align_corners=False
                ).type_as(inputs)
                targets = F.interpolate(
                    targets.float(), 
                    size=tuple(self.image_size), 
                    mode='bilinear', 
                    align_corners=False
                ).type_as(targets)
        else:
            imgs = torch.from_numpy(self.ds.isel(time=inds).data.values)
            if self.drop_hline > 0:
                imgs = imgs[:, :, :-self.drop_hline]
            if self.image_size is not None:
                imgs = F.interpolate(
                    imgs.float(), 
                    size=tuple(self.image_size), 
                    mode='bilinear', 
                    align_corners=False
                ).type_as(imgs)

            inputs = imgs[:self.hist_frames]
            targets = imgs[self.hist_frames:]   
        if self.total_frames==1:
            target_time = [init_time]
        else:
            target_time = [init_time + pd.Timedelta(hours=(t) * self.freq) for t in range(1, 1+self.total_frames-self.hist_frames)]
                    #    pd.to_datetime(self.id_to_time[idx+t]) for t in range(1, 1+self.total_frames-self.hist_frames)]
        data = dict(
            times_init=init_time,
            times_target=target_time,
            inputs=inputs,
            targets=targets,
        )
        if self.extra_info!=[]:
            for info_ in self.extra_info:
                if info_ == 'dlrtm':
                    # take index of sp
                    name_list = self.ds.channel.data.tolist()
                    data['name_list'] = name_list

        if self.cache_dir:
            file_name = os.path.join(self.cache_dir, init_time.strftime("%Y%m%d-%H.pt"))
            # input_dir = os.path.join(self.cache_dir, init_time.strftime("%Y%m%d-%H"))
            # file_name = random.choice(glob.glob(input_dir + f"/*.pt"))
            assert os.path.exists(file_name), file_name
            try:
                data["inputs"] = torch.load(file_name)
            except:
                self.logger(f"load {input_name} failed !!!")
                return None

        return data

@DATASETS.register()
class Ocean_super(Dataset):
    def __init__(
        self,
        data_name,
        data_air_name,
        data_super_name,
        hist_frames,
        fcst_frames,
        start_frames=0,
        freq=6,
        interval=1,
        drop_hline=0,
        size_divisor=1,
        training=True,
        inference_only=False,
        training_stage=0,
        image_size=None,
        sample_dates=[],
        cache_dir="",
        data_extra_name=None,
        years=('19790101', '20161231'),
        remove_channels=[],
        extra_info=[],
        coder_pretrain=False,
        out_chans=None,
        data_part_name=None,
        data_splited=False,
    ):  
        if isinstance(fcst_frames, int):
            fcst_frames = 1 + np.arange(fcst_frames)
            
        if training:
            fcst_frames += start_frames
        
        total_frames = hist_frames + (max(fcst_frames) if not coder_pretrain else 0)

        self.freq = freq
        self.start_frames = start_frames
        self.hist_frames = hist_frames
        self.fcst_frames = fcst_frames
        self.total_frames = total_frames
        self.drop_hline = drop_hline   
        self.size_divisor = size_divisor     
        self.interval = interval
        self.training = training
        self.cache_dir = cache_dir
        self.image_size = image_size
        self.inference_only = inference_only
        self.extra_info = extra_info
        self.coder_pretrain = coder_pretrain
        self.out_chans = out_chans
        self.data_splited = data_splited
        self.data_part_name = data_part_name
        self.training_stage = training_stage

        ds = xr.open_zarr(data_name, consolidated=True)
        ds_super = xr.open_zarr(data_super_name, consolidated=True)
        times = np.intersect1d(ds.time, ds_super.time)
        self.ds_super = ds_super.sel(time=times)

        ds_air = xr.open_zarr(data_air_name, consolidated=True)
        times = np.intersect1d(ds.time, ds_air.time)
        self.ds_air = ds_air.sel(time=times)

        ds = ds.sel(time=times)

        if remove_channels != []:
            all_channel_name = list(ds.channel.data)
            for c in remove_channels:
                all_channel_name.remove(c)
            ds = ds.sel(channel=all_channel_name)

        ds = ds.sel(time=slice(*years))
        ds = ds.drop_duplicates(dim='time') # 删除重复时间点
        if freq==24 and pd.to_datetime(ds.time[0].values).hour==12:
            freq_ = 12
        else:
            freq_ = freq
        hit_time_ = [t for t in ds.time.values if pd.to_datetime(t).hour % freq_ == 0]
        counter = Counter(hit_time_)
        # 只保留出现一次的元素
        hit_time = [t for t in hit_time_ if counter[t] == 1]
        print('Remove the repeat time: ', len(hit_time_) - len(hit_time))

        self.ds = ds.sel(time=hit_time)
        
        times = self.ds.time.data

        self.inds = make_seq(
            self.ds, total_frames, 
            freq=freq, interval=interval, 
        )

        self.time_to_id = {times[i+hist_frames-1]: i for i in self.inds}
        self.id_to_time = {i: times[i+hist_frames-1] for i in self.inds}
        self.update_index(sample_dates)
        self.init_times = [self.id_to_time[i] for i in self.inds]
        
        if self.data_splited:
            self.ds_parted = []
            for p_n in range(9):
                cur_p = xr.open_zarr(os.path.join(self.data_part_name, 'region_'+str(p_n)), consolidated=True).drop_duplicates(dim='time').sel(time=hit_time)
                self.ds_parted.append(cur_p)
            

        self.logger = logging.getLogger(__name__)
        stage = "train" if self.training else "test"
        self.logger.info(f"{stage}_times: {self.init_times[0]} ~ {self.init_times[-1]} = {len(self)}")

    def update_index(self, sample_dates=[]):
        if len(sample_dates) > 0:
            inds = []
            for t in sample_dates:
                if t in self.time_to_id:
                    inds.append(self.time_to_id[t])
            self.inds = inds
        
    def __len__(self):
        N = len(self.inds)
        if not self.training:
            N = N // self.size_divisor * self.size_divisor
        return N

    def _rand_another(self):
        return np.random.randint(len(self))

    def __getitem__(self, idx, input_only=False):
        while True:
            data = self.prepare_data(idx, input_only=input_only)

            if self.training and data is None:
                idx = self._rand_another()
                continue
            init_time = data["times_init"]
            t1 = init_time - pd.Timedelta(hours=(self.hist_frames-1)*self.freq)
            t2 = init_time
            times = pd.date_range(t1, t2, freq=str(self.freq)+'h')
            inputs_air = torch.from_numpy(self.ds_air.sel(time=times).data.values)
            data['inputs_air'] = torch.nan_to_num(inputs_air)[:,:,:-1]
            # target
            ff = self.fcst_frames[-1] if isinstance(self.fcst_frames, np.ndarray) else self.fcst_frames
            t1 = init_time + pd.Timedelta(hours=self.freq)
            t2 = init_time + pd.Timedelta(hours=(ff) * self.freq)
            times = pd.date_range(t1, t2, freq=str(self.freq)+'h')
            try:
                target = torch.from_numpy(self.ds_air.sel(time=times).data.values)
            except:
                print(times)
            target = torch.nan_to_num(target)[:,:,:-1]
            data["targets_air"] = target
            # super
            if self.inference_only:
                return data
            if self.training_stage!=0:
                time = data["times_target"] #data["times_target"] [init_time]
                target = torch.from_numpy(self.ds_super.sel(time=time).data.values)
                # print(target.shape)
                # print(data["targets"].shape)
                target = torch.nan_to_num(target) 
                data["targets_super"] = target
            return data

    def prepare_data(self, i, input_only=False):
        # start = time.perf_counter()
        idx = self.inds[i] # 22519
        inds = np.arange(idx, idx + self.total_frames)
        init_time = pd.to_datetime(self.id_to_time[idx])

        lft_inds = inds[:self.hist_frames]
        rht_inds = inds[self.hist_frames:] if len(inds)!=1 else inds

        if input_only or self.inference_only:
            inputs = torch.from_numpy(self.ds.isel(time=lft_inds).data.values)
            # inputs = torch.nan_to_num(inputs)
            if self.drop_hline > 0:
                inputs = inputs[:, :, :-self.drop_hline]

            data = dict(
                times_init=init_time,
                inputs=inputs,
            )            
            return data

        if self.training:
            rht_inds = rht_inds[self.start_frames:] if len(rht_inds)!=1 else rht_inds
        else:
            rht_inds = rht_inds[self.fcst_frames - 1] if len(rht_inds)!=1 else rht_inds
        
        inds = np.concatenate([lft_inds, rht_inds])
        if self.out_chans is not None:
            inputs = torch.from_numpy(self.ds.isel(time=inds).isel(time=slice(0, self.hist_frames)).data.values)
            targets = torch.from_numpy(self.ds.isel(time=inds).isel(time=slice(self.hist_frames, self.total_frames)).isel(channel=slice(0, self.out_chans)).data.values)

            if self.drop_hline > 0:
                inputs = inputs[:, :, :-self.drop_hline]
                targets = targets[:, :, :-self.drop_hline]
            if self.image_size is not None:
                inputs = F.interpolate(
                    inputs.float(), 
                    size=tuple(self.image_size), 
                    mode='bilinear', 
                    align_corners=False
                ).type_as(inputs)
                targets = F.interpolate(
                    targets.float(), 
                    size=tuple(self.image_size), 
                    mode='bilinear', 
                    align_corners=False
                ).type_as(targets)
        else:
            imgs = torch.from_numpy(self.ds.isel(time=inds).data.values)
            if self.drop_hline > 0:
                imgs = imgs[:, :, :-self.drop_hline]
            if self.image_size is not None:
                imgs = F.interpolate(
                    imgs.float(), 
                    size=tuple(self.image_size), 
                    mode='bilinear', 
                    align_corners=False
                ).type_as(imgs)

            inputs = imgs[:self.hist_frames]
            targets = imgs[self.hist_frames:]   
        # targets = torch.nan_to_num(targets)
        if self.total_frames==1:
            target_time = [init_time]
        else:
            target_time = [init_time + pd.Timedelta(hours=(t) * self.freq) for t in range(1, 1+self.total_frames-self.hist_frames)]
                    #    pd.to_datetime(self.id_to_time[idx+t]) for t in range(1, 1+self.total_frames-self.hist_frames)]
        data = dict(
            times_init=init_time,
            times_target=target_time,
            inputs=inputs,
            targets=targets,
        )
        if self.extra_info!=[]:
            for info_ in self.extra_info:
                if info_ == 'dlrtm':
                    # take index of sp
                    name_list = self.ds.channel.data.tolist()
                    data['name_list'] = name_list

        if self.cache_dir:
            file_name = os.path.join(self.cache_dir, init_time.strftime("%Y%m%d-%H.pt"))
            # input_dir = os.path.join(self.cache_dir, init_time.strftime("%Y%m%d-%H"))
            # file_name = random.choice(glob.glob(input_dir + f"/*.pt"))
            assert os.path.exists(file_name), file_name
            try:
                data["inputs"] = torch.load(file_name)
            except:
                self.logger(f"load {input_name} failed !!!")
                return None

        return data

@DATASETS.register()
class HYCOM_parted(HYCOM):
    def __init__(
        self,
        test_part=0,
        *args, **kwargs
    ):  
        super().__init__(*args, **kwargs)
        self.part_num = 9
        self.test_part = test_part

    def __getitem__(self, idx, input_only=False):
        p_i = np.random.randint(self.part_num)
        if not self.training and self.test_part>=0:
            p_i = -1
        data = super().__getitem__(idx, p_i=p_i, input_only=input_only)
        return data

    def prepare_data(self, i, p_i=None, input_only=False):
        if self.test_part < 0:
            p_i = np.array(-self.test_part-1)
        idx = self.inds[i]
        inds = np.arange(idx, idx + self.total_frames)
        init_time = pd.to_datetime(self.id_to_time[idx])

        lft_inds = inds[:self.hist_frames]
        rht_inds = inds[self.hist_frames:] if len(inds)!=1 else inds

        if input_only or self.inference_only:
            if self.training or (self.test_part < 0):
                inputs = torch.from_numpy(self.ds_parted[p_i].isel(time=lft_inds).data.values)
            else:
                inputs = torch.from_numpy(self.ds.isel(time=lft_inds).data.values)

            if self.drop_hline > 0:
                inputs = inputs[:, :, :-self.drop_hline]

            data = dict(
                times_init=init_time,
                inputs=inputs,
                p_i=torch.tensor(p_i)
            )            
            return data

        if self.training or (self.test_part < 0):
            rht_inds = rht_inds[self.start_frames:] if len(rht_inds)!=1 else rht_inds
        else:
            rht_inds = rht_inds[self.fcst_frames - 1] if len(rht_inds)!=1 else rht_inds
        
        inds = np.concatenate([lft_inds, rht_inds])
        if self.out_chans is not None:
            if self.training or (self.test_part < 0):
                inputs = torch.from_numpy(self.ds_parted[p_i].isel(time=inds).isel(time=slice(0, self.hist_frames)).data.values)
                targets = torch.from_numpy(self.ds_parted[p_i].isel(time=inds).isel(time=slice(self.hist_frames, self.total_frames)).isel(channel=slice(0, self.out_chans)).data.values)
            else:
                inputs = torch.from_numpy(self.ds.isel(time=inds).isel(time=slice(0, self.hist_frames)).data.values)
                targets = torch.from_numpy(self.ds.isel(time=inds).isel(time=slice(self.hist_frames, self.total_frames)).isel(channel=slice(0, self.out_chans)).data.values)
            
            if self.drop_hline > 0:
                inputs = inputs[:, :, :-self.drop_hline]
                targets = targets[:, :, :-self.drop_hline]
            if self.image_size is not None:
                inputs = F.interpolate(
                    inputs.float(), 
                    size=tuple(self.image_size), 
                    mode='bilinear', 
                    align_corners=False
                ).type_as(inputs)
                targets = F.interpolate(
                    targets.float(), 
                    size=tuple(self.image_size), 
                    mode='bilinear', 
                    align_corners=False
                ).type_as(targets)
        else:
            if self.training or (self.test_part < 0):
                imgs = torch.from_numpy(self.ds_parted[p_i].isel(time=inds).data.values)
            else:
                imgs = torch.from_numpy(self.ds.isel(time=inds).data.values)
            if self.drop_hline > 0:
                imgs = imgs[:, :, :-self.drop_hline]
            if self.image_size is not None:
                imgs = F.interpolate(
                    imgs.float(), 
                    size=tuple(self.image_size), 
                    mode='bilinear', 
                    align_corners=False
                ).type_as(imgs)

            inputs = imgs[:self.hist_frames]
            targets = imgs[self.hist_frames:]   
        # targets = torch.nan_to_num(targets)
        if self.total_frames==1:
            target_time = [init_time]
        else:
            target_time = [init_time + pd.Timedelta(hours=(t) * self.freq) for t in range(1, 1+self.total_frames-self.hist_frames)]
                    #    pd.to_datetime(self.id_to_time[idx+t]) for t in range(1, 1+self.total_frames-self.hist_frames)]

        data = dict(
            times_init=init_time,
            times_target=target_time,
            inputs=inputs,
            targets=targets,
            p_i=torch.tensor(p_i)
        )
        if self.extra_info!=[]:
            for info_ in self.extra_info:
                if info_ == 'dlrtm':
                    # take index of sp
                    name_list = self.ds[p_i].channel.data.tolist()
                    data['name_list'] = name_list

        if self.cache_dir:
            file_name = os.path.join(self.cache_dir, init_time.strftime("%Y%m%d-%H.pt"))
            # input_dir = os.path.join(self.cache_dir, init_time.strftime("%Y%m%d-%H"))
            # file_name = random.choice(glob.glob(input_dir + f"/*.pt"))
            assert os.path.exists(file_name), file_name
            try:
                data["inputs"] = torch.load(file_name)
            except:
                self.logger(f"load {input_name} failed !!!")
                return None

        return data

@DATASETS.register()
class HYCOM_VAE(Dataset):
    def __init__(
        self,
        data_name,
        freq=6,
        interval=1,
        drop_hline=0,
        size_divisor=1,
        training=True,
        inference_only=False,
        image_size=None,
        sample_dates=[],
        cache_dir="",
        data_extra_name=None,
        years=('19790101', '20161231'),
        remove_channels=[],
        extra_info=[],
    ):  

        self.freq = freq
        self.drop_hline = drop_hline   
        self.size_divisor = size_divisor     
        self.interval = interval
        self.training = training
        self.cache_dir = cache_dir
        self.image_size = image_size
        self.inference_only = inference_only
        self.extra_info = extra_info

        ds = xr.open_zarr(data_name, consolidated=True)
        if data_extra_name is not None:
            ds_extra = xr.open_zarr(data_extra_name, consolidated=True).transpose('time', 'channel', 'lat', 'lon').rename({'issrd': 'data'})
            ds = xr.concat([ds, ds_extra], dim="channel")

        if remove_channels != []:
            all_channel_name = list(ds.channel.data)
            for c in remove_channels:
                all_channel_name.remove(c)
            ds = ds.sel(channel=all_channel_name)

        ds = ds.sel(time=slice(*years))
        ds = ds.drop_duplicates(dim='time') # 删除重复时间点
        hit_time_ = [t for t in ds.time.values if pd.to_datetime(t).hour % freq == 0]
        counter = Counter(hit_time_)
        # 只保留出现一次的元素
        hit_time = [t for t in hit_time_ if counter[t] == 1]
        print('Remove the repeat time: ', len(hit_time_) - len(hit_time))

        self.ds = ds.sel(time=hit_time)
        
        times = self.ds.time.data

        self.inds = make_seq(
            self.ds, 1, 
            freq=freq, interval=interval, 
        )

        self.time_to_id = {times[i]: i for i in self.inds}
        self.id_to_time = {i: times[i] for i in self.inds}
        self.update_index(sample_dates)
        self.init_times = [self.id_to_time[i] for i in self.inds]
        self.logger = logging.getLogger(__name__)
        stage = "train" if self.training else "test"
        self.logger.info(f"{stage}_times: {self.init_times[0]} ~ {self.init_times[-1]} = {len(self)}")

    def update_index(self, sample_dates=[]):
        if len(sample_dates) > 0:
            inds = []
            for t in sample_dates:
                if t in self.time_to_id:
                    inds.append(self.time_to_id[t])
            self.inds = inds
        
    def __len__(self):
        N = len(self.inds)
        if not self.training:
            N = N // self.size_divisor * self.size_divisor
        return N

    def _rand_another(self):
        return np.random.randint(len(self))

    def __getitem__(self, idx, input_only=False):
        while True:
            data = self.prepare_data(idx, input_only=input_only)

            if self.training and data is None:
                idx = self._rand_another()
                continue

            return data

    def prepare_data(self, i, input_only=False):
        # start = time.perf_counter()
        idx = self.inds[i] # 22519
        inds = [idx]
        init_time = pd.to_datetime(self.id_to_time[idx])

        if input_only or self.inference_only:
            inputs = torch.from_numpy(self.ds.isel(time=inds).data.values)
            # inputs = torch.nan_to_num(inputs)
            if self.drop_hline > 0:
                inputs = inputs[:, :, :-self.drop_hline]

            data = dict(
                times_init=init_time,
                inputs=inputs,
            )            
            return data

        imgs = torch.from_numpy(self.ds.isel(time=inds).data.values)
        if self.drop_hline > 0:
            imgs = imgs[:, :, :-self.drop_hline]
        if self.image_size is not None:
            imgs = F.interpolate(
                imgs.float(), 
                size=tuple(self.image_size), 
                mode='bilinear', 
                align_corners=False
            ).type_as(imgs)

        inputs = imgs
        targets = imgs
        target_time = [init_time]
        data = dict(
            times_init=init_time,
            times_target=target_time,
            inputs=inputs,
            targets=targets,
        )
        if self.extra_info!=[]:
            for info_ in self.extra_info:
                if info_ == 'dlrtm':
                    # take index of sp
                    name_list = self.ds.channel.data.tolist()
                    data['name_list'] = name_list

        if self.cache_dir:
            file_name = os.path.join(self.cache_dir, init_time.strftime("%Y%m%d-%H.pt"))
            # input_dir = os.path.join(self.cache_dir, init_time.strftime("%Y%m%d-%H"))
            # file_name = random.choice(glob.glob(input_dir + f"/*.pt"))
            assert os.path.exists(file_name), file_name
            try:
                data["inputs"] = torch.load(file_name)
            except:
                self.logger(f"load {input_name} failed !!!")
                return None

        # data_time = time.perf_counter() - start
        # print(f"load data time: {data_time:.2f}s")
        return data

@DATASETS.register()
class Glory12_MixAir(HYCOM):
    def __init__(self, data_air_name, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ds_air = xr.open_zarr(data_air_name, consolidated=True)
        self.ds_air = self.ds_air.drop_duplicates(dim='time') # 删除重复时间点
        new_time = self.ds_air.time + pd.Timedelta(hours=12)
        # 更新dataset的时间坐标
        self.ds_air = self.ds_air.assign_coords(time=new_time)

    def __getitem__(self, idx):
        data = super().__getitem__(idx, input_only=False)
        init_time = data["times_init"]
        t1 = init_time - pd.Timedelta(hours=(self.hist_frames-1)*self.freq)
        t2 = init_time
        # t1 = init_time + pd.Timedelta(hours=self.freq)
        # t2 = init_time + pd.Timedelta(hours=self.freq)
        times = pd.date_range(t1, t2, freq=str(self.freq)+'h')
        inputs_air = torch.from_numpy(self.ds_air.sel(time=times).data.values)
        data['inputs_air'] = torch.nan_to_num(inputs_air)
        if inputs_air.shape[2]*2 != inputs_air.shape[3]:
            data['inputs_air'] = data['inputs_air'][:,:,:-1]
        # target
        ff = self.fcst_frames[-1] if isinstance(self.fcst_frames, np.ndarray) else self.fcst_frames
        t1 = init_time + pd.Timedelta(hours=self.freq)
        t2 = init_time + pd.Timedelta(hours=(ff+1) * self.freq)
        times = pd.date_range(t1, t2, freq=str(self.freq)+'h')
        target = torch.from_numpy(self.ds_air.sel(time=times).data.values)
        target = torch.nan_to_num(target)[:,:,:-1]

        data["targets_air"] = target
        return data
    
@DATASETS.register()
class MixERA5(NewERA5):
    def __init__(self, mix_name,  mixup=False, padone=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mixup = mixup
        self.padone = padone
        self.input = xr.open_zarr(mix_name, consolidated=True)

    def random_mixup(self, v1, v2):
        ch = min(v1.shape[1], v2.shape[1])
        r = np.random.beta(32.0, 32.0)
        v = v1[:, :ch] * r + (1 - r) * v2[:, :ch]
        return v

    def __getitem__(self, idx):
        data = super().__getitem__(idx)
        input = data["inputs"]
        t2 = data["times"]
        t1 = t2 - pd.Timedelta(hours=6)

        if t1 in self.input.time and t2 in self.input.time:
            img = torch.from_numpy(self.input.sel(time=[t1, t2]).data.values)
            img = torch.nan_to_num(img)

            if self.padone:
                img = torch.cat([img[:, :, :1], img], dim=2)

            if self.training and self.mixup:
                if np.random.rand() < 0.1:
                    img = self.random_mixup(input, img)   

            c, h, w = img.shape[-3:]
            input[:, :c, :h, :w] = img

        data["inputs"] = input
        return data

@DATASETS.register()
class InterpERA5(NewERA5):
    def __init__(self, data_name_hourly, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ds_hourly = xr.open_zarr(data_name_hourly, consolidated=True)
        self.match_index()

    def match_index(self):
        def is_valid(init_time):
            for _, step in enumerate(self.fcst_frames):
                t1 = init_time + pd.Timedelta(hours=(step - 1) * self.freq + 1)
                t2 = init_time + pd.Timedelta(hours=step * self.freq)            
                for t in pd.date_range(t1, t2, freq='1h'):
                    if t not in self.ds_hourly.time:
                        return False 
            return True   
        self.inds = [i for i in self.inds if is_valid(self.id_to_time[i])]


    def __getitem__(self, idx):
        data = super().__getitem__(idx, input_only=True)
        init_time = data["times_init"]

        if self.inference_only:
            return data

        targets = []
        for i, step in enumerate(self.fcst_frames):
            t1 = init_time + pd.Timedelta(hours=(step - 1) * self.freq + 1)
            t2 = init_time + pd.Timedelta(hours=step * self.freq)   
            times = pd.date_range(t1, t2, freq='1h')
            target = torch.from_numpy(self.ds_hourly.sel(time=times).data.values)
            target = torch.nan_to_num(target) 
            targets.append(target)

        data["targets"] = torch.cat(targets, dim=0)
        return data
    
