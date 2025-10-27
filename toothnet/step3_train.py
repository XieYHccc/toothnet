import argparse
from train_configs import train_config_maker
from toothnet.generator import get_generator_set
from toothnet.trainer import Trainer

def parse_args():
    parser = argparse.ArgumentParser(description='Train a model')
    parser.add_argument('--model_name', default="tsegnet", type=str, help = "model name. list: tsegnet | tgnet_fps/tgnet_bdl | pointnet | pointnetpp | dgcnn | pointtransformer")
    parser.add_argument('--config_path', default="train_configs/tsegnet.py", type=str, help = "train config file path.")
    parser.add_argument('--experiment_name', default="tsegnet_0620", type=str, help = "experiment name.")
    parser.add_argument('--input_data_dir_path', default="../preprocessed_data", type=str, help = "input data dir path.")
    parser.add_argument('--train_data_split_txt_path', default="../preprocessed_data/train_list.txt", type=str, help = "train cases list file path.")
    parser.add_argument('--val_data_split_txt_path', default="../preprocessed_data/val_list.txt", type=str, help = "val cases list file path.")
    return parser.parse_args()

def main(args):
    config = train_config_maker.get_train_config(
        args.config_path,
        args.experiment_name,
        args.input_data_dir_path,
        args.train_data_split_txt_path,
        args.val_data_split_txt_path,
    )

    model = None
    if args.model_name == "pointnet":
        from models.pointnet_model import PointNetModel
        from models.pointnet_module import PointNetModule
        model = PointNetModel(config, PointNetModule)

    generator_set = get_generator_set(config, False)
    print(f"train set batch num: {len(generator_set[0])}")
    print(f"validation set batch num: {len(generator_set[1])}")
    trainer = Trainer(config=config, model=model, gen_set=generator_set)
    trainer.run()

