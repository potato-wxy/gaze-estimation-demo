import torch.nn as nn
import torch
from .modules import resnet50
# from modules import resnet18
from .subject_attention import SubjectAttentionLayer


# class gaze_causal_network(nn.Module):
#     def __init__(self, d_in=512, d_m=256, d_out=512,):   #AAAI setting
#     # def __init__(self, d_in=256, d_m=128, d_out=256, ):
#         super(gaze_causal_network, self).__init__()
#         self.d_in = d_in
#         self.d_m = d_m
#         self.d_out = d_out
#         self.output_channel = 512
#         # self.output_channel = 256
#         self.app_network = resnet50(pretrained=True)
#         # self.id_network = resnet50(pretrained=True)
#         # self.projector = nn.Linear(self.output_channel, self.d_in)
#         self.subject_attention = SubjectAttentionLayer(
#             self.d_in, self.d_m, self.d_out)
#
#         self.fea_app = nn.Sequential(
#             nn.Linear(2048, 512),
#             nn.ReLU(inplace=True),
#         )
#         # self.fea_id = nn.Sequential(
#         #     nn.Linear(2048, 512),
#         #     nn.ReLU(inplace=True),
#         # )
#         # self.fea_app = nn.Sequential(
#         #     nn.Linear(2048, 256),
#         #     nn.ReLU(inplace=True),
#         # )
#         # self.fea_id = nn.Sequential(
#         #     nn.Linear(2048, 256),
#         #     nn.ReLU(inplace=True),
#         # )
#
#         # self.fuse_fc = nn.Linear(1024, 512)
#         self.gaze_fc = nn.Linear(512, 2)
#         # self.gaze_fc = nn.Linear(512, 2)
#         # self.gaze_fc = nn.Sequential(
#         #     nn.Linear(1024, 256),
#         #     nn.ReLU(inplace=True),
#         #     nn.Linear(256, 2)
#         # )
#
#         # self.fuse_fc = nn.Linear(512, 256)
#         # self.gaze_fc = nn.Linear(256, 2)
#
#     def forward(self, all_x, subject_infos=None):
#
#         # Res_id_s = self.id_network(s_x)
#         # Res_id_s = Res_id_s.view(Res_id_s.size(0), -1)  # tensor:(24, 2048)
#         # fea_id_s = self.fea_id(Res_id_s)   # 24*512  该特征用于计算id_loss
#         #
#         # Res_id_q = self.id_network(q_x)
#         # Res_id_q = Res_id_q.view(Res_id_q.size(0), -1)  # tensor:(36, 2048)
#         # fea_id_q = self.fea_id(Res_id_q)  # 36*512
#         # fea_id = torch.cat((fea_id_s, fea_id_q), 0)  # 60*512
#         #
#         # all_x = torch.cat((s_x, q_x), 0)
#         # fea_idCausal = torch.cat((fea_id_s, fea_id_q), 0)  # 60*512
#
#         Res_app = self.app_network(all_x)
#         Res_app = Res_app.view(Res_app.size(0), -1)  # 60*2048
#         fea_app = self.fea_app(Res_app)  # 60*256
#
#         fea_appCausal = fea_app
#
#         # 将fea_app输入到因果模块计算attention
#         if subject_infos:
#            fea_appCausal = self.subject_attention(fea_appCausal, subject_infos)  # 60*512
#
#         # concat_fea = torch.cat((fea_app, fea_appCausal), 1)  # 60*1024
#         # gaze = self.gaze_fc(concat_fea)
#         gaze = self.gaze_fc(fea_appCausal)
#
#         return gaze, fea_appCausal  # fea_app:512, fea_appCausal:512

class gaze_causal_network(nn.Module):
    def __init__(self, d_in=512, d_m=256, d_out=512, ):
        super(gaze_causal_network, self).__init__()
        self.d_in = d_in
        self.d_m = d_m
        self.d_out = d_out
        self.output_channel = 512
        self.app_network = resnet50(pretrained=True)
        self.id_network = resnet50(pretrained=True)
        # self.projector = nn.Linear(self.output_channel, self.d_in)
        self.subject_attention = SubjectAttentionLayer(
            self.d_in, self.d_m, self.d_out)
        # self.causal_final = nn.Sequential(
        #     nn.Linear(self.d_out, 256),
        #     nn.LeakyReLU(inplace=True),
        # )
        self.fea_app = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
        )
        self.fea_id = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
        )
        # self.fuse_fc = nn.Linear(1024, 512)
        self.gaze_fc = nn.Linear(1024, 2)

    def forward(self, all_x, subject_infos=None):
        Res_id = self.id_network(all_x)
        Res_id = Res_id.view(Res_id.size(0), -1)  # tensor:(24, 2048)
        fea_id = self.fea_id(Res_id)  # 24*512  该特征用于计算id_loss

        # Res_id_q = self.id_network(q_x)
        # Res_id_q = Res_id_q.view(Res_id_q.size(0), -1)  # tensor:(36, 2048)
        # fea_id_q = self.fea_id(Res_id_q)  # 36*512
        # fea_id = torch.cat((fea_id_s, fea_id_q), 0)  # 60*512

        # all_x = torch.cat((s_x, q_x), 0)
        # fea_idCausal = torch.cat((fea_id_s, fea_id_q), 0)  # 60*512

        Res_app = self.app_network(all_x)
        Res_app = Res_app.view(Res_app.size(0), -1)  # 60*2048
        fea_app = self.fea_app(Res_app)  # 60*256

        fea_appCausal = fea_app

        # 将fea_id输入到因果模块计算attention
        if subject_infos:
            fea_appCausal = self.subject_attention(fea_appCausal, subject_infos)  # 60*512

        # fake_fea_id = torch.zeros_like(fea_id)
        # fake_fea_appCausal = torch.zeros_like(fea_appCausal)
        # final_fea = torch.cat((fea_appCausal, fake_fea_id), 1)  # 60*1024
        final_fea = torch.cat((fea_appCausal, fea_id), 1)  # 60*1024
        # fuse_fea = self.fuse_fc(final_fea)
        gaze = self.gaze_fc(final_fea)

        return gaze, fea_appCausal  # fea_id:512, fea_causal:512
