import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

class SpatialConv2D(nn.Module):
    """空间特征提取层 - 将2D空间网格转换为patch embeddings"""
    def __init__(self, in_channels=8, d_model=256, kernel_size=3, padding=1):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, d_model//2, kernel_size, padding=padding)
        self.feature_projection = nn.Linear(d_model//2, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        # x: (batch, channels, height, width) = (batch, 8, 7, 7)
        batch_size = x.size(0)
        
        # 卷积提取空间特征
        spatial_feat = self.conv2d(x)  # (batch, d_model//2, 7, 7)
        spatial_feat = F.relu(spatial_feat)
        
        # 展平并投影
        spatial_feat = spatial_feat.permute(0, 2, 3, 1)  # (batch, 7, 7, d_model//2)
        spatial_feat = spatial_feat.view(batch_size, 49, -1)  # (batch, 49, d_model//2)
        
        # 特征投影
        output = self.feature_projection(spatial_feat)  # (batch, 49, d_model)
        output = self.layer_norm(output)
        
        return output

class CrossVarAttention(nn.Module):
    """多变量交叉注意力模块 - 学习不同海洋变量的重要性权重"""
    def __init__(self, d_model=256, num_vars=8):
        super().__init__()
        self.num_vars = num_vars
        self.d_model = d_model
        
        # 为每个变量创建独立的处理路径
        self.var_processors = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(num_vars)
        ])
        
        # 变量间注意力
        self.var_attention = nn.MultiheadAttention(d_model, num_heads=8, batch_first=True)
        self.variable_fusion = nn.Linear(d_model, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x, var_info):
        # x: (batch, 49, d_model)
        # var_info: (batch, 49, 8) - 原始变量信息用于权重计算
        batch_size, seq_len, _ = x.shape
        
        # 计算变量重要性权重
        var_weights = F.softmax(var_info.mean(dim=1), dim=-1)  # (batch, 8)
        
        # 应用变量权重
        weighted_features = []
        for i in range(self.num_vars):
            var_feat = self.var_processors[i](x)  # (batch, 49, d_model)
            weighted_feat = var_feat * var_weights[:, i:i+1, None]  # 广播权重
            weighted_features.append(weighted_feat)
        
        # 融合所有变量特征
        fused_features = torch.stack(weighted_features, dim=2)  # (batch, 49, 8, d_model)
        fused_features = fused_features.sum(dim=2)  # (batch, 49, d_model)
        
        # 自注意力进一步融合
        attn_output, _ = self.var_attention(fused_features, fused_features, fused_features)
        
        # 残差连接和层归一化
        output = self.layer_norm(x + self.variable_fusion(attn_output))
        
        return output

class RelativePositionalEncoding(nn.Module):
    """相对位置编码 - 编码7x7网格内的相对空间关系"""
    def __init__(self, d_model=256, height=7, width=7):
        super().__init__()
        self.d_model = d_model
        self.height = height
        self.width = width
        
        # 创建相对位置编码
        pe = torch.zeros(height * width, d_model)
        
        for h in range(height):
            for w in range(width):
                pos = h * width + w
                
                # 相对于中心点(3,3)的位置
                rel_h = h - 3  # [-3, 3]
                rel_w = w - 3  # [-3, 3]
                
                # 高度维度编码
                for i in range(0, d_model//2, 2):
                    pe[pos, i] = math.sin(rel_h / (10000 ** (2*i/d_model)))
                    pe[pos, i+1] = math.cos(rel_h / (10000 ** (2*i/d_model)))
                
                # 宽度维度编码
                for i in range(d_model//2, d_model, 2):
                    pe[pos, i] = math.sin(rel_w / (10000 ** (2*i/d_model)))
                    pe[pos, i+1] = math.cos(rel_w / (10000 ** (2*i/d_model)))
        
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, 49, d_model)
        
    def forward(self, x):
        # x: (batch, 49, d_model)
        return x + self.pe

class PositionalAwareTransformer(nn.Module):
    """位置感知Transformer编码器"""
    def __init__(self, d_model=256, num_heads=8, num_layers=4, dim_feedforward=512):
        super().__init__()
        self.pos_encoding = RelativePositionalEncoding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        
    def forward(self, x):
        # 添加位置编码
        x = self.pos_encoding(x)
        
        # Transformer编码
        output = self.transformer_encoder(x)
        
        return output

class Matrix2PointAggregation(nn.Module):
    """矩阵到点聚合模块 - 将49个空间位置聚合为单点特征"""
    def __init__(self, d_model=256):
        super().__init__()
        # 可学习的注意力权重
        self.attention_weights = nn.Linear(d_model, 1)
        self.adaptive_pooling = nn.AdaptiveAvgPool1d(1)
        
        # 中心位置偏置（中心点是第24个位置：3*7+3=24）
        self.center_bias = nn.Parameter(torch.zeros(49))
        self.center_bias.data[24] = 1.0  # 中心点初始权重更高
        
    def forward(self, x):
        # x: (batch, 49, d_model)
        batch_size, seq_len, d_model = x.shape
        
        # 计算注意力权重
        attention_scores = self.attention_weights(x).squeeze(-1)  # (batch, 49)
        attention_scores = attention_scores + self.center_bias  # 添加中心偏置
        attention_weights = F.softmax(attention_scores, dim=-1)  # (batch, 49)
        
        # 加权聚合
        weighted_features = x * attention_weights.unsqueeze(-1)  # (batch, 49, d_model)
        aggregated_features = weighted_features.sum(dim=1, keepdim=True)  # (batch, 1, d_model)
        
        return aggregated_features

class MonthlyTemporalEncoder(nn.Module):
    """月度时间编码器 - 处理季节性时间特征"""
    def __init__(self, d_model=256):
        super().__init__()
        self.seasonal_mlp = nn.Sequential(
            nn.Linear(2, d_model//2),     # cos_month, sin_month
            nn.ReLU(),
            nn.Linear(d_model//2, d_model),
            nn.LayerNorm(d_model)
        )
        
    def forward(self, input_data):
        # 从输入数据中提取时间特征（假设在channel 5和6）
        cos_month = input_data[:, 5, 0, 0]  # (batch,) 取任意空间位置
        sin_month = input_data[:, 6, 0, 0]  # (batch,) 所有位置都相同
        
        seasonal_input = torch.stack([cos_month, sin_month], dim=-1)  # (batch, 2)
        seasonal_features = self.seasonal_mlp(seasonal_input)  # (batch, d_model)
        
        return seasonal_features

class TemporalSpatialFusion(nn.Module):
    """时空融合模块 - 融合空间聚合特征和时间特征"""
    def __init__(self, d_model=256):
        super().__init__()
        self.fusion_gate = nn.Linear(d_model * 2, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, spatial_features, temporal_features):
        # spatial_features: (batch, 1, d_model)
        # temporal_features: (batch, d_model)
        
        temporal_expanded = temporal_features.unsqueeze(1)  # (batch, 1, d_model)
        
        # 门控融合
        concat_features = torch.cat([spatial_features, temporal_expanded], dim=-1)  # (batch, 1, 2*d_model)
        gate = torch.sigmoid(self.fusion_gate(concat_features))  # (batch, 1, d_model)
        
        fused_features = gate * spatial_features + (1 - gate) * temporal_expanded
        fused_features = self.layer_norm(fused_features)
        
        return fused_features

class TemperatureRegressor(nn.Module):
    """温度预测头 - 回归对应层数的温度"""
    def __init__(self, d_model=256, hidden_dim=128, num_layers=1):
        super().__init__()
        self.num_layers = num_layers
        
        # 主回归路径
        self.regressor = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim//2, num_layers)  # 输出层数对应的温度
        )
        
        # 残差连接
        self.residual_mlp = nn.Linear(d_model, num_layers)
        
    def forward(self, x):
        # x: (batch, 1, d_model)
        x = x.squeeze(1)  # (batch, d_model)
        
        main_output = self.regressor(x)  # (batch, num_layers)
        residual_output = self.residual_mlp(x)  # (batch, num_layers)
        
        # 残差连接
        final_output = main_output + 0.1 * residual_output  # 残差权重较小
        
        return final_output

class HierarchicalOceanTransformer(nn.Module):
    """
    Hierarchical Ocean Transformer (HOT) 
    用于海洋温度垂直剖面重构的完整模型
    """
    def __init__(self, 
                 in_channels=8, 
                 d_model=256, 
                 num_heads=8, 
                 num_layers=4, 
                 dim_feedforward=512,
                 num_depth_layers=1):
        super().__init__()
        
        # 1. 空间特征提取层
        self.spatial_conv2d = SpatialConv2D(in_channels, d_model)
        
        # 2. 多变量交叉注意力模块
        self.cross_var_attention = CrossVarAttention(d_model, in_channels)
        
        # 3. 位置感知Transformer编码器
        self.positional_transformer = PositionalAwareTransformer(
            d_model, num_heads, num_layers, dim_feedforward
        )
        
        # 4. 矩阵到点聚合模块
        self.matrix2point = Matrix2PointAggregation(d_model)
        
        # 5. 时间编码器
        self.temporal_encoder = MonthlyTemporalEncoder(d_model)
        
        # 6. 时空融合模块
        self.temporal_spatial_fusion = TemporalSpatialFusion(d_model)
        
        # 7. 温度预测头
        self.temperature_regressor = TemperatureRegressor(d_model, num_layers=num_depth_layers)
        
    def forward(self, x):
        """
        Args:
            x: (batch, channels, height, width) = (batch, 8, 7, 7) - 输入海洋数据
            包含8个变量: [ADT, SST, curl_tau, Lon, Lat, cos_month, sin_month, clim]
            
        Returns:
            (batch, num_depth_layers) - 预测的各层温度
        """
        batch_size = x.size(0)
        
        # 1. 空间特征提取
        spatial_features = self.spatial_conv2d(x)  # (batch, 49, d_model)
        
        # 2. 多变量交叉注意力
        # 将输入重新整理为变量信息用于注意力权重计算
        var_info = x.permute(0, 2, 3, 1).view(batch_size, 49, 8)  # (batch, 49, 8)
        cross_att_features = self.cross_var_attention(spatial_features, var_info)
        
        # 3. 位置感知Transformer编码
        transformer_features = self.positional_transformer(cross_att_features)
        
        # 4. 空间聚合
        aggregated_features = self.matrix2point(transformer_features)  # (batch, 1, d_model)
        
        # 5. 时间特征提取
        temporal_features = self.temporal_encoder(x)  # (batch, d_model)
        
        # 6. 时空融合
        fused_features = self.temporal_spatial_fusion(aggregated_features, temporal_features)
        
        # 7. 最终预测
        temperature_prediction = self.temperature_regressor(fused_features)  # (batch, num_depth_layers)
        
        return temperature_prediction