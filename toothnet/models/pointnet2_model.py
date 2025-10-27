import torch
from toothnet.models.toothnet_loss import tooth_class_loss
from toothnet.models.base_model import BaseModel
from toothnet.models.loss_meter import LossMap

def get_loss(gt_seg_label_1, sem_1):
    tooth_class_loss_1 = tooth_class_loss(sem_1, gt_seg_label_1, 17)
    return {
        "tooth_class_loss_1": (tooth_class_loss_1, 1),
    }

class PointNet2Model(BaseModel):
    def step(self, batch_idx, batch_item, phase):
        self._set_model(phase)

        points = batch_item["feat"].cuda()
        #l0_xyz = batch_item["feat"][:, :3, :].cuda()
        # centroids = batch_item[1].cuda()
        seg_label = batch_item["gt_seg_label"].cuda()

        inputs = [points, seg_label]

        if phase == "train":
            l0_points, l3_points, l0_xyz, l3_xyz, offset_result, dist_result, cls_pred = self.module(inputs)
        else:
            with torch.no_grad():
                l0_points, l3_points, l0_xyz, l3_xyz, offset_result, dist_result, cls_pred = self.module(inputs)
        loss_meter = LossMap()
        loss_meter.add_loss_by_dict(get_loss(seg_label, cls_pred))

        if phase == "train":
            loss_sum = loss_meter.get_sum()
            self.optimizer.zero_grad()
            loss_sum.backward()
            self.optimizer.step()

        return loss_meter