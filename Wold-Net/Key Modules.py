

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as torch_init

'''
# All code and model weights will be released upon paper acceptance.
'''


'''
# Partial module
'''

def weights_init(m):
    if isinstance(m, (nn.Linear, nn.Conv1d)):
        torch_init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0)


class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dropout=0.3):
        super(Block, self).__init__()

        padding = (kernel_size - 1) // 2

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        out = self.relu(out)
        return out

'''
# Train module:

'''
import torch
import numpy as np
from eval import eval_p
import os
import options
import torch.nn.functional as F
args = options.parser.parse_args()


def test(test_loader, model, device, args):
    result = {}
    for i, data in enumerate(test_loader):
        feature, data_video_name = data
        feature = feature.to(device)
        seq_len = torch.sum(torch.max(torch.abs(feature), dim=2)[0] > 0, 1)

        with torch.no_grad():
            element_logits,_,_,_ = model(feature, seq_len)
            element_logits = torch.mean(element_logits, dim=0)
        element_logits = element_logits.cpu().data.numpy().reshape(-1)

        result[data_video_name[0]] = element_logits
    return result



binary_CE_loss = torch.nn.BCELoss(reduction='mean')

def orthogonality_loss(features1, features2):

    f1 = features1.permute(0, 2, 1)
    f2 = features2.permute(0, 2, 1)

    B, T, D = f1.shape
    f1_flat = f1.reshape(-1, D)
    f2_flat = f2.reshape(-1, D)



    f1_normalized = F.normalize(f1_flat, p=2, dim=1)
    f2_normalized = F.normalize(f2_flat, p=2, dim=1)


    correlation_matrix = torch.matmul(f1_normalized.t(), f2_normalized)

    loss = torch.norm(correlation_matrix, 'fro')**2 / (B * T)

    return loss


def KMXMILL_individual(element_logits,
                       seq_len,
                       labels,
                       device,
                       loss_type='CE',
                       args=args
                       ):
    k = np.ceil(seq_len / args.k).astype('int32')

    instance_logits = torch.zeros(0).to(device)
    real_label = torch.zeros(0).to(device)
    real_size = int(element_logits.shape[0])
    for i in range(real_size):
        k[i] = min(k[i], seq_len[i])
        tmp, tmp_index = torch.topk(element_logits[i][:seq_len[i]], k=int(k[i]), dim=0)

        instance_logits = torch.cat((instance_logits, tmp), dim=0)
        if labels[i] == 1:
            real_label = torch.cat((real_label, torch.ones((int(k[i]), 1)).to(device)), dim=0)
        else:
            real_label = torch.cat((real_label, torch.zeros((int(k[i]), 1)).to(device)), dim=0)

    if loss_type == 'CE':
        milloss = binary_CE_loss(input=instance_logits, target=real_label)
        return milloss


def train(epochs, train_loader, all_test_loader, args, model, optimizer, logger, device, save_path):
    [test_loader] = all_test_loader
    itr = 0

    if not os.path.exists(os.path.join('./result', save_path)):
        os.makedirs(os.path.join('./result', save_path))

    with open(os.path.join('./result', save_path, 'result.txt'), mode='w') as f:
        for key, value in vars(args).items():
            f.write('%s:%s\n' % (key, value))

    if args.pretrained_ckpt:
        checkpoint = torch.load(args.pretrained_ckpt)
        model.load_state_dict(checkpoint)
        print(f'Model loaded weights from {args.pretrained_ckpt}')
    else:
        print('Model is trained from scratch')

    for epoch in range(epochs):
        model.train()
        for i, data in enumerate(train_loader):
            itr += 1
            [anomaly_features_v, normaly_features_v], [anomaly_label, normaly_label] = data

            visual_features = torch.cat((anomaly_features_v.squeeze(0), normaly_features_v.squeeze(0)), dim=0)
            videolabels = torch.cat((anomaly_label.squeeze(0), normaly_label.squeeze(0)), dim=0)

            seq_len = torch.sum(torch.max(visual_features.abs(), dim=2)[0] > 0, dim=1).numpy()
            visual_features = visual_features[:, :np.max(seq_len), :].float().to(device)

            element_logits,features_path1,features_path2,prediction_error = model(visual_features, seq_len)

            ce_loss = KMXMILL_individual(element_logits, seq_len, videolabels, device, loss_type='CE')
            ortho_loss = orthogonality_loss(features_path1, features_path2)*1e-4

            if prediction_error.shape[1] > 0:

                loss_prediction = torch.mean(prediction_error)


                local_energy = torch.mean(features_path1[:, :, 1:] ** 2, dim=1)  # (B, T-1)

                vx = local_energy - torch.mean(local_energy)
                vy = prediction_error - torch.mean(prediction_error)

                loss_correlation = -torch.sum(vx * vy) / \
                                   (torch.sqrt(torch.sum(vx ** 2)) + 1e-6) / \
                                   (torch.sqrt(torch.sum(vy ** 2)) + 1e-6)
            else:
                loss_prediction = torch.tensor(0.0, device=device)
                loss_correlation = torch.tensor(0.0, device=device)


            total_loss = ce_loss + ortho_loss + loss_prediction + loss_correlation

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            if itr % args.snapshot == 0 and not itr == 0:
                model.eval()
                test_result_dict = test(test_loader, model, device, args)
                eval_p(itr=itr, dataset=args.dataset_name, predict_dict=test_result_dict, logger=logger,
                       save_path=save_path, plot=args.plot, args=args)
                model.train()







