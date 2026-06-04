import torch.utils.data as data
import os
class ListDataset(data.Dataset):
    def __init__(self, root, dataset, path_list, transform=None, target_transform=None,
                 co_transform=None, loader=None, datatype=None):

        self.root = root
        self.dataset = dataset
        self.img_path_list =path_list
        self.transform = transform
        self.target_transform = target_transform
        self.co_transform = co_transform
        self.loader = loader
        self.datatype = datatype

    # def __getitem__(self, index):
    #     img_path = self.img_path_list[index][:-1]
    #     # We do not consider other datsets in this work
    #     #assert self.dataset == 'bsd500'
    #     assert (self.transform is not None) and (self.target_transform is not None)

    #     inputs, label = self.loader(img_path, img_path.replace('_img.jpg', '_label.png'))

    #     if self.co_transform is not None:
    #         inputs, label = self.co_transform([inputs], label)

    #     if self.transform is not None:
    #         image = self.transform(inputs[0])

    #     if self.target_transform is not None:
    #         label = self.target_transform(label)

    #     return image, label
    
    # def __getitem__(self, index):
    #     name = self.img_path_list[index].strip()
    # # We do not consider other datsets in this work
    #    # assert self.dataset == 'bsd500'
    #     assert (self.transform is not None) and (self.target_transform is not None)

    #     img_path = os.path.join(self.root, 'Images', name + '.jpg')
    #     label_path = os.path.join(self.root, 'TrainId', name + '_segmentation.png')

    #     inputs, label = self.loader(img_path, label_path)

    #     if self.co_transform is not None:
    #         inputs, label = self.co_transform([inputs], label)

    #     if self.transform is not None:
    #         image = self.transform(inputs[0])

    #     if self.target_transform is not None:
    #         label = self.target_transform(label)

    #     return image, label



    def __getitem__(self, index):
        name = self.img_path_list[index].strip()
        assert (self.transform is not None) and (self.target_transform is not None)

        # img_path = os.path.join(self.root, 'train', 'seq1', 'Images', name + '.jpg')
        # label_path = os.path.join(self.root, 'train_id', 'seq1', 'TrainId', name + '_segmentation.png')

        # img_path = os.path.join(self.root, 'trainz640480', name + '.jpg')
        # label_path = os.path.join(self.root, 'train_idz640480', name + '_segmentation.png')


        # img_path = os.path.join(self.root, 'trainz1008752', 'seq1', 'Images', name + '.jpg')
        # label_path = os.path.join(self.root, 'train_idz1008752', 'seq1', 'TrainId', name + '_segmentation.png')


        # img_path = os.path.join(self.root, 'trainuavorder1200720', 'seq1', 'Images', name + '.png')
        # label_path = os.path.join(self.root, 'train_iduavorder1200720', 'seq1', 'TrainId', name + '.png')


        # img_path = os.path.join('/root/autodl-tmp/uav/cityscapeimageoriginal', name + '.png')
        # label_path = os.path.join('/root/autodl-tmp/uav/cityscapemaskoriginal', name + '.png')

       # img_path = os.path.join('/root/autodl-tmp/uav/deeplab/cityscapeimageoriginal', name + '.png')
      #  label_path = os.path.join('/root/autodl-tmp/uav/deeplab/cityscapemaskoriginal', name + '.png')
        img_path = os.path.join('/root/autodl-tmp/uav/JPEGImages', name + '.png')
        label_path = os.path.join('/root/autodl-tmp/uav/SegmentationClass', name + '.png')
#ssh -p 16321 root@connect.cqa1.seetacloud.com
        inputs, label = self.loader(img_path, label_path)

        if self.co_transform is not None:
            inputs, label = self.co_transform([inputs], label)

        if self.transform is not None:
            image = self.transform(inputs[0])

        if self.target_transform is not None:
            label = self.target_transform(label)

        return image, label


    def __len__(self):
        return len(self.img_path_list)
