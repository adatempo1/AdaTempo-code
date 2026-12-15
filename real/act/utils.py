import os

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader


def _episode_path(dataset_dir, episode_id):
    return os.path.join(dataset_dir, f'episode_{episode_id}.hdf5')


def _valid_length(root):
    stored_length = root['/action'].shape[0]
    return min(int(root.attrs.get('valid_length', stored_length)), stored_length)


class EpisodicDataset(torch.utils.data.Dataset):
    def __init__(self, episode_ids, dataset_dir, camera_names, norm_stats, arm_delay_time,
                 use_depth_image, use_robot_base, max_episode_len):
        super().__init__()
        self.episode_ids = episode_ids
        self.dataset_dir = dataset_dir
        self.camera_names = camera_names
        self.norm_stats = norm_stats
        self.is_sim = None
        self.use_depth_image = use_depth_image
        self.arm_delay_time = arm_delay_time
        self.use_robot_base = use_robot_base
        self.max_episode_len = max_episode_len
        self.__getitem__(0)

    def __len__(self):
        return len(self.episode_ids)

    def __getitem__(self, dataset_index):
        episode_id = self.episode_ids[dataset_index]
        dataset_path = _episode_path(self.dataset_dir, episode_id)

        with h5py.File(dataset_path, 'r') as root:
            is_sim = root.attrs['sim']
            is_compress = root.attrs['compress']
            valid_len = _valid_length(root)
            if valid_len < 1:
                raise ValueError(f'No valid frames in {dataset_path}')

            action_dim = root['/action'].shape[1] + (2 if self.use_robot_base else 0)
            start_ts = np.random.choice(valid_len)

            # This repository trains ACT on the next follower qpos rather than /action.
            actions = root['/observations/qpos'][1:valid_len]
            last_qpos = root['/observations/qpos'][valid_len - 1]
            actions = np.concatenate((actions, last_qpos[np.newaxis, :]), axis=0)
            qpos = root['/observations/qpos'][start_ts]
            if self.use_robot_base:
                qpos = np.concatenate((qpos, root['/base_action'][start_ts]), axis=0)

            image_dict = {}
            image_depth_dict = {}
            for cam_name in self.camera_names:
                if is_compress:
                    encoded_image = root[f'/observations/images/{cam_name}'][start_ts]
                    image_dict[cam_name] = cv2.imdecode(encoded_image, 1)
                else:
                    image_dict[cam_name] = root[f'/observations/images/{cam_name}'][start_ts]
                if self.use_depth_image:
                    image_depth_dict[cam_name] = root[f'/observations/images_depth/{cam_name}'][start_ts]

            action_start = max(0, start_ts - self.arm_delay_time)
            action = actions[action_start:valid_len]
            if self.use_robot_base:
                action = np.concatenate((action, root['/base_action'][action_start:valid_len]), axis=1)
            action_len = valid_len - action_start

        self.is_sim = is_sim
        padded_action = np.zeros((self.max_episode_len, action_dim), dtype=np.float32)
        padded_action[:action_len] = action
        action_is_pad = np.zeros(self.max_episode_len)
        action_is_pad[action_len:] = 1

        all_cam_images = np.stack([image_dict[name] for name in self.camera_names], axis=0)
        image_data = torch.from_numpy(all_cam_images)
        image_data = torch.einsum('k h w c -> k c h w', image_data) / 255.0

        image_depth_data = np.zeros(1, dtype=np.float32)
        if self.use_depth_image:
            all_depth_images = np.stack([image_depth_dict[name] for name in self.camera_names], axis=0)
            image_depth_data = torch.from_numpy(all_depth_images) / 255.0

        qpos_data = torch.from_numpy(qpos).float()
        qpos_data = (qpos_data - self.norm_stats['qpos_mean']) / self.norm_stats['qpos_std']
        action_data = torch.from_numpy(padded_action).float()
        action_data = (action_data - self.norm_stats['qpos_mean']) / self.norm_stats['qpos_std']
        action_is_pad = torch.from_numpy(action_is_pad).bool()
        return image_data, image_depth_data, qpos_data, action_data, action_is_pad


def get_norm_stats(dataset_dir, num_episodes, use_robot_base):
    all_qpos_data = []
    all_action_data = []
    example_qpos = None

    for episode_idx in range(num_episodes):
        dataset_path = _episode_path(dataset_dir, episode_idx)
        with h5py.File(dataset_path, 'r') as root:
            valid_len = _valid_length(root)
            if valid_len < 1:
                raise ValueError(f'No valid frames in {dataset_path}')
            qpos = root['/observations/qpos'][:valid_len]
            action = root['/action'][:valid_len]
            if use_robot_base:
                base_action = root['/base_action'][:valid_len]
                qpos = np.concatenate((qpos, base_action), axis=1)
                action = np.concatenate((action, base_action), axis=1)
        example_qpos = qpos
        all_qpos_data.append(torch.from_numpy(qpos))
        all_action_data.append(torch.from_numpy(action))

    # Concatenation supports episodes that end at different frame counts.
    all_qpos_data = torch.cat(all_qpos_data, dim=0)
    all_action_data = torch.cat(all_action_data, dim=0)
    action_mean = all_action_data.mean(dim=0, keepdim=True)
    action_std = torch.clip(all_action_data.std(dim=0, keepdim=True), 1e-2, np.inf)
    qpos_mean = all_qpos_data.mean(dim=0, keepdim=True)
    qpos_std = torch.clip(all_qpos_data.std(dim=0, keepdim=True), 1e-2, np.inf)

    return {
        'action_mean': action_mean.numpy().squeeze(),
        'action_std': action_std.numpy().squeeze(),
        'qpos_mean': qpos_mean.numpy().squeeze(),
        'qpos_std': qpos_std.numpy().squeeze(),
        'example_qpos': example_qpos,
    }


def load_data(dataset_dir, num_episodes, arm_delay_time, use_depth_image,
              use_robot_base, camera_names, batch_size_train, batch_size_val):
    print(f'\nData from: {dataset_dir}\n')
    if num_episodes < 2:
        raise ValueError('At least two episodes are required for a train/validation split.')

    episode_lengths = []
    for episode_idx in range(num_episodes):
        with h5py.File(_episode_path(dataset_dir, episode_idx), 'r') as root:
            episode_lengths.append(_valid_length(root))
    if min(episode_lengths) < 1:
        raise ValueError(f'Invalid episode lengths: {episode_lengths}')
    max_episode_len = max(episode_lengths)
    print(f'Episode lengths: min={min(episode_lengths)}, max={max_episode_len}')

    shuffled_indices = np.random.permutation(num_episodes)
    split_index = max(1, int(0.8 * num_episodes))
    train_indices = shuffled_indices[:split_index]
    val_indices = shuffled_indices[split_index:]
    norm_stats = get_norm_stats(dataset_dir, num_episodes, use_robot_base)

    dataset_args = (dataset_dir, camera_names, norm_stats, arm_delay_time,
                    use_depth_image, use_robot_base, max_episode_len)
    train_dataset = EpisodicDataset(train_indices, *dataset_args)
    val_dataset = EpisodicDataset(val_indices, *dataset_args)
    train_dataloader = DataLoader(
        train_dataset, batch_size=batch_size_train, shuffle=True, pin_memory=True,
        num_workers=1, prefetch_factor=1)
    val_dataloader = DataLoader(
        val_dataset, batch_size=batch_size_val, shuffle=True, pin_memory=True,
        num_workers=1, prefetch_factor=1)
    return train_dataloader, val_dataloader, norm_stats, train_dataset.is_sim


def sample_box_pose():
    ranges = np.vstack(([0.0, 0.2], [0.4, 0.6], [0.05, 0.05]))
    cube_position = np.random.uniform(ranges[:, 0], ranges[:, 1])
    return np.concatenate([cube_position, np.array([1, 0, 0, 0])])


def sample_insertion_pose():
    peg_ranges = np.vstack(([0.1, 0.2], [0.4, 0.6], [0.05, 0.05]))
    peg_position = np.random.uniform(peg_ranges[:, 0], peg_ranges[:, 1])
    peg_pose = np.concatenate([peg_position, np.array([1, 0, 0, 0])])

    socket_ranges = np.vstack(([-0.2, -0.1], [0.4, 0.6], [0.05, 0.05]))
    socket_position = np.random.uniform(socket_ranges[:, 0], socket_ranges[:, 1])
    socket_pose = np.concatenate([socket_position, np.array([1, 0, 0, 0])])
    return peg_pose, socket_pose


def compute_dict_mean(epoch_dicts):
    result = {key: None for key in epoch_dicts[0]}
    for key in result:
        result[key] = sum(epoch_dict[key] for epoch_dict in epoch_dicts) / len(epoch_dicts)
    return result


def detach_dict(data):
    return {key: value.detach() for key, value in data.items()}


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
