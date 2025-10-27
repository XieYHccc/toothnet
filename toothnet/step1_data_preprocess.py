import argparse
import os
import sys
import numpy as np
import trimesh
import torch

from glob import glob
from data_utils import load_json
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from lib.pointops.functions import pointops

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source_mesh_data_path',
                        default="D:/phd/dataset/data_obj_parent_directory", type=str,
                        help="data path in which original obj/stl data are saved")
    parser.add_argument('--source_json_data_path',
                        default="D:/phd/dataset/data_json_parent_directory", type=str,
                        help="data path in which original .json data are saved")
    parser.add_argument('--preprocessed_data_path', default="../preprocessed_data_16000_samples", type=str,
                        help="data path in which processed data will be saved")
    return parser.parse_args()

def pc_normalize(pc):
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
    pc = pc / m
    return pc

def farthest_point_sample(point, npoint):
    """
    Input:
        xyz: pointcloud data, [N, D]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [npoint, D]
    """
    N, D = point.shape
    xyz = point[:,:3]
    centroids = np.zeros((npoint,))
    distance = np.ones((N,)) * 1e10
    farthest = np.random.randint(0, N)
    for i in range(npoint):
        centroids[i] = farthest
        centroid = xyz[farthest, :]
        dist = np.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = np.argmax(distance, -1)
    point = point[centroids.astype(np.int32)]
    return point

def torch_to_numpy(cuda_arr):
    return cuda_arr.cpu().detach().numpy()

def farthest_point_sample_torch(points, npoint):
    if points.shape[0]<=npoint:
        raise "new fps error"
    points = torch.from_numpy(np.array(points)).type(torch.float).cuda()
    idx = pointops.furthestsampling(points, torch.tensor([points.shape[0]]).cuda().type(torch.int), torch.tensor([npoint]).cuda().type(torch.int))
    return torch_to_numpy(idx).reshape(-1)

def main(args):
    os.makedirs(os.path.join(args.preprocessed_data_path), exist_ok=True)

    # get all the obj and stl files
    obj_path_ls = glob(os.path.join(args.source_mesh_data_path, "**/*.obj"), recursive=True)
    # stl_path_ls = glob(os.path.join(args.source_mesh_data_path, "**/*.obj"), recursive=True)

    # get all the json files
    json_path_map = {}
    for dir_path in [x[0] for x in os.walk(args.source_json_data_path)][1:]:
        for json_path in glob(os.path.join(dir_path, "*.json")):
            json_path_map[os.path.basename(json_path).split(".")[0]] = json_path

    # process
    for i in range(len(obj_path_ls)):
        print(f"processing: {i} {obj_path_ls[i]}")

        basename = os.path.basename(obj_path_ls[i]).split(".")[0]
        assert basename in json_path_map
        loaded_json = load_json(json_path_map[basename])
        labels = np.array(loaded_json['labels']).reshape(-1, 1)

        # map FDI labels to 0-16
        if loaded_json['jaw'] == 'lower':
            labels -= 20
        labels[labels // 10 == 1] %= 10
        labels[labels // 10 == 2] = (labels[labels // 10 == 2] % 10) + 8
        labels[labels < 0] = 0

        mesh = trimesh.load_mesh(obj_path_ls[i], process=False, maintain_order=True)
        pos_array = np.array(mesh.vertices)
        if pos_array.shape[0] < 16000:
            print(f"mesh file {obj_path_ls[i]} only have {pos_array.shape[0]} vertices, dropped...")
            continue

        normal_array = np.array(mesh.vertex_normals)
        assert normal_array.shape[0] == labels.shape[0] == pos_array.shape[0]

        # normalize the data
        pos_array = pc_normalize(pos_array)
        # stds = np.std(pos_array, axis=0)
        # pos_array -= np.mean(pos_array, axis=0) / stds
        # pos_array = ((pos_array - pos_array.min(axis=0)) / (pos_array.max(axis=0) - pos_array.min(axis=0))) * 2 - 1

        labeled_vertices = np.concatenate([pos_array, normal_array, labels], axis=1)
        # downsample the data
        samples_indexes = farthest_point_sample_torch(pos_array, 16000)
        labeled_vertices = labeled_vertices[samples_indexes]
        # labeled_vertices = farthest_point_sample(labeled_vertices, 16000)

        np.save(os.path.join(args.preprocessed_data_path, f"{str(basename)}_sampled_points.npy"), labeled_vertices)


if __name__ == "__main__":
    args = parse_args()
    main(args)
