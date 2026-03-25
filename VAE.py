__author__ = 'Eric'


"""
变分自编码器(VAE)
一种模仿学习，将数据编码为连续的隐空间，然后再解码回原数据
变分：对函数做优化

相对于自编码器的优势：
利用高斯分布代替了离散隐空间输出，使得数据编码分布更加紧密，能够使用连续值进行数据解码生成（插值采样），很容易去做生成
变分贝叶斯（VB），概率分布【p(o|x)=(p(x|o)p(o))/p(x)】
解决了自编码器（AE）隐空间离散的问题

预测的是一个后验分布p(z|x)
输出的是一个高斯分布q(z|x)近似它
"""

"""
自编码器（AE）：通过数值的方式描述潜在空间（离散、不连续）【单值描述】，
确定值u（离散分布，不同u之间的值可能生成的图片为空白图片）

变分自编码器（VAE）：以概率的方式描述潜在空间（连续）【概率分布描述】，
带随机性Z = 均值（确定值u）+方差*偏移【其实就是让原来的确定值变得有一点偏移（基于高斯分布），不是原来那么确定，这样网络学到的就是连续分布而非离散了】

编码时候：将给定的输入的每个潜在特征表示为概率分布
解码时：将从每个潜在状态分布中随机采样（生成多样性），生成一个向量作为解码器模型的输入

- AE隐空间是稀疏的（只有训练数据点所在的位置有值）
- AE两点之间的区域可能是空的（没有对应任何有效图像）
- AE插值可能产生无效结果
"""

def theoretical_explanation():
    """
    理论解释：为什么VAE必须使用KL散度而不是MSE

    ============================================================================
    1. 概率论基础
    ============================================================================
    VAE的核心目标是最大化观测数据的边缘似然：
        p(x) = ∫ p(x|z)p(z) dz

    其中：
        - p(x|z): 解码器，给定潜变量z生成x的概率
        - p(z): 潜变量的先验分布（通常取标准正态分布N(0,1)）
        - q(z|x): 编码器，给定x推断z的后验分布（我们实际学到的）

    我们想用q(z|x)来近似真实后验p(z|x)。根据变分推断理论：
        log p(x) = KL(q(z|x) || p(z|x)) + ELBO

    其中：
        - KL(q(z|x) || p(z|x)): 近似后验与真实后验的KL散度（≥0）
        - ELBO: 证据下界，由重建项和KL项组成

    由于真实后验p(z|x)无法计算，我们最大化ELBO，等价于最小化KL散度。
    这是严格的数学推导，不是启发式方法！

    ============================================================================
    2. 生成能力保证
    ============================================================================
    使用KL散度（准确说是ELBO中的KL项）能够保证：

    ① 潜空间分布标准化
        - 迫使q(z|x)接近标准正态分布N(0,1)
        - 所有编码的潜变量都集中在原点附近且方差适中

    ② 可采样的生成空间
        - 由于q(z|x) ≈ N(0,1)，我们可以从N(0,1)中随机采样z
        - 将采样的z输入解码器即可生成新样本
        - 这保证了模型的生成能力

    ③ 潜空间的连续性
        - 标准正态分布是连续的、平滑的
        - 两个相近的z会生成相似的x
        - 允许在潜空间进行插值、编辑等操作

    ============================================================================
    3. MSE惩罚的失败案例
    ============================================================================
    如果试图用MSE来替代KL项（例如直接惩罚μ和σ²）：

    问题①：无法保证p(z)的分布形态
        - MSE只惩罚数值大小，不惩罚分布形状
        - 学到的q(z|x)可能完全不是正态分布
        - 从任意分布采样没有理论依据

    问题②：无法保证可生成性
        - 如果q(z|x)坍缩成确定值（σ²→0），就无法采样
        - 如果q(z|x)过于分散，采样的z可能生成无意义的内容
        - MSE的线性惩罚无法有效控制这种情况

    问题③：退化解风险
        - 模型可能学到对所有x都输出相同的z
        - 这样重建损失可能很小，但完全没有泛化能力
        - MSE惩罚无法检测这种退化

    ============================================================================
    4. 思想实验：为什么MSE会失败
    ============================================================================
    考虑两种情况，假设μ=0（均值匹配）：

    情况A：σ² = 1.0（完美匹配目标分布）
         MSE惩罚 = μ² + σ² = 0 + 1.0 = 1.0
         KL散度 = 0.5*(μ² + σ² - log(σ²) - 1)
                = 0.5*(0 + 1.0 - 0 - 1) = 0

    情况B：σ² = 0.1（方差过小，后验坍缩风险）
         MSE惩罚 = μ² + σ² = 0 + 0.1 = 0.1
         KL散度 = 0.5*(0 + 0.1 - log(0.1) - 1)
                = 0.5*(0 + 0.1 + 2.3026 - 1)
                = 0.5*(1.4026) = 0.7013

    关键洞察：
        - MSE认为情况B更好（0.1 < 1.0）
        - KL正确指出情况B更差（0.7013 > 0）
        - 为什么？因为情况B（σ²=0.1）会导致后验坍缩
        - 模型会失去随机性，变成确定性的编码器
        - 无法再从潜空间采样生成新样本

    这就是KL散度中 -log(σ²) 项的作用：
        - 当σ² < 1时，-log(σ²) > 0，产生额外惩罚
        - 当σ² → 0时，-log(σ²) → +∞，形成无限大的惩罚墙
        - 这有效防止了后验坍缩

    ============================================================================
    5. 实际效果对比总结
    ============================================================================

    KL散度的优势：
        ✓ 理论基础严谨（来自变分推断）
        ✓ 潜空间有结构（服从标准正态分布）
        ✓ 可以生成新样本（从先验分布采样）
        ✓ 插值平滑（连续的潜空间）
        ✓ 可解释性强（每个维度有统计意义）
        ✓ 有闭式解（计算高效）

    MSE惩罚的缺陷：
        ✗ 缺乏理论保证（启发式方法）
        ✗ 潜空间可能无结构（分布不确定）
        ✗ 生成质量差（不知道从哪里采样）
        ✗ 容易过拟合（可能学到退化解）
        ✗ 无法防止后验坍缩（缺乏对数墙）
        ✗ 超参数难调（权重需要手动平衡）

    ============================================================================
    6. 结论
    ============================================================================
    KL散度在VAE中不仅仅是"一个损失项"这么简单：

    ① 它是变分推断理论的自然产物
        - 从最大化p(x)的目标出发，通过数学推导必然得到KL项
        - 这是概率图模型的标准方法

    ② 它提供了生成能力的理论保证
        - 确保学到的q(z|x)接近先验p(z)
        - 使得"从先验采样→解码"成为有效的生成策略

    ③ 它的非对称性和对数项是精心设计的
        - 非对称性体现了近似分布与真实分布的不同代价
        - 对数项提供了防止后验坍缩的"安全阀"

    所以，虽然KL散度的公式看起来复杂，但每一部分都有明确的物理意义：
        - μ²: 把潜变量拉向原点
        - σ²: 温和地惩罚方差过大
        - -log(σ²): 严厉地惩罚方差过小（防坍缩）
        - -1: 归一化，使最优解在(0,1)

    这就是为什么VAE必须使用KL散度，而不能用MSE简单替代的根本原因！
    """
    pass  # 这只是注释说明，不需要执行



"""
重构损失（Reconstuction loss）:
重构损失衡量了解码器将潜在变量重新映射为原始数据的能力，即重构的准确性。
它通常使用均方误差（MSE）或交叉熵（Cross entropy）来计算原始数据与重构数据之间的差异。
作用是促使解码器学习将潜在变量恢复为原始数据的能力，确保生成的数据尽可能接近输入的样本。

KL散度（Kullback-Leibler Divergence）:【用来衡量两个概率分布相似性（距离）的工具】>=0，越相似，值越小
KL散度则用来约束变量分布与先验分布（在VAE中，先验分布通常假设为标准正态分布（高斯分布））之间的相似性。
作用是帮助模型学习到更加连续和有意义的潜在表示，同时避免过拟合

KL散度 = 强迫潜空间"填满"，不留空洞
就像要求：
AE：可以在纸上任意点画点（有空隙）——为了能"任意采样"生成新图片
VAE：必须把整张纸涂满（无空隙）
关键理解：KL散度不是要"收敛"到0，而是要"维持"在某个值！
KL散度的三大作用：1. 填满潜空间2. 保证可生成性3. 保证平滑过渡
"""
#=================================导包=======================================
import numpy as np
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader,random_split
from torchvision import datasets
from torchvision import transforms
import matplotlib.pyplot as plt
import pandas as pd
import netron
from collections import OrderedDict

# 在文件开头定义
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


"""
变分自编码器的原理：
对隐变量的分布做出假设，并通过变分推断的方法来学习隐变量的分布参数

具体步骤：
1、假设潜在变量的分布服从一个先验分布（通常为高斯分布或均匀分布）
2、编码器将输入数据映射为隐变量的均值和方差，从中抽样得到隐变量的采样值
3、通过最小化重构数据与原始数据之间的重建误差，使重构数据尽量接近真实数据L_restruct
4、通过最小化潜在变量的KL散度和先验分布之间的差异来确保潜在变量的先验和后验分布尽可能接近L_KL
5、增加了一个对潜在空间Z的正态分布约束
"""
# =================================设置超参数=================================
# 查看当前环境是否有GPU，有则使用，否则使用CPU
device = torch.device("cuda:0" if torch.cuda.is_available() else 'cpu')

# 定义超参数
random_seed = 456
learning_rate = 0.001
num_epoch = 100
batch_size = 256
latent_dim = 2  # 使用2维潜空间便于可视化

print("="*60)
print("VAE Training Configuration")
print("="*60)
print(f"Device: {device}")
print(f"Random Seed: {random_seed}")
print(f"Learning Rate: {learning_rate}")
print(f"Number of Epochs: {num_epoch}")
print(f"Batch Size: {batch_size}")
print(f"Latent Dimension: {latent_dim}")
print("="*60)

# 设置随机种子（确保可重复性）
torch.manual_seed(random_seed)
np.random.seed(random_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
#==================================01构建编码器=================================
class VariationalEncoder(nn.Module):
    #定义模型初始化
    def __init__(self,latent_dims):
        super(VariationalEncoder, self).__init__()
        self.conv1 = nn.Conv2d(1,8,3,stride=2,padding=1)
        self.conv2 = nn.Conv2d(8,16,3,stride=2,padding=1)
        self.batch2 = nn.BatchNorm2d(16)                    #BN层防止内部协变量偏移
        self.conv3 = nn.Conv2d(16,32,3,stride=2,padding=0)
        self.linear1 = nn.Linear(3*3*32,128)
        self.linear2 = nn.Linear(128,latent_dims)
        self.linear3 = nn.Linear(128,latent_dims)
        #定义一个标准正太分布
        self.N = torch.distributions.Normal(0,1)
        self.N.loc = self.N.loc.cuda()
        self.N.scale = self.N.scale.cuda()
        self.k1 = 0

    #定义前向传播路径
    def forward(self,x):
        """
        z_i = exp(log(σ_i))) x ε_i + u_i
        z_i ~ N(u_i,(σ_i)²)
        ε_i【权重】
        KL[N(u,σ²)||N(0,1)]=1/2∑(-logσ_i+(σ_i)²+(u_i)²-1)【(u_i)²-1均值惩罚，-log(σ_i)方差缩小惩罚，(σ_i)²方差扩大惩罚，-1：零点校准】

        如何反向传播？（可求导）
        加入：
        重参数技巧（Reparameterization Trick）随机采样+生成连续隐变量
        z = u + ε ⊙ σ（点乘、逐元素相乘）
        """
        x = x.to(device)
        x = F.relu(self.conv1(x))
        x = F.relu(self.batch2(self.conv2(x)))
        x = F.relu(self.conv3(x))
        #展平为一维数据
        x = torch.flatten(x,start_dim=1)
        x = F.relu(self.linear1(x))
        mu = self.linear2(x)
        sigma = torch.exp(self.linear3(x))
        #定义编码器的输出
        z = mu+sigma*self.N.sample(mu.shape)            #z = u + ε ⊙ σ（点乘、逐元素相乘）
        # KL = 0.5 * Σ(μ² + σ² - log(σ²) - 1)
        #self.k1 = 0.5 * (mu**2 + sigma**2 - torch.log(sigma**2) - 1).sum()
        return z,mu,torch.log(sigma**2)


#==================================02构建解码器=================================
class Decoder(nn.Module):
    def __init__(self,latent_dims):
        super(Decoder,self).__init__()
        ##Linear section
        self.decoder_lin = nn.Sequential(
            #first linear layer
            nn.Linear(latent_dims,128),
            nn.ReLU(True),
            #Second Linear layer
            nn.Linear(128,3*3*32),
            nn.ReLU(True),
        )
        ###Unflatten
        self.unflatten = nn.Unflatten(dim=1,unflattened_size=(32,3,3))

        ###Convolutional section
        self.decoder_conv = nn.Sequential(
            #First transposed Convolution
            nn.ConvTranspose2d(32,16,3,stride=2,output_padding = 0),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            #Second transposed Convolution
            nn.ConvTranspose2d(16,8,3,stride=2,padding=1,output_padding = 1),
            nn.BatchNorm2d(8),
            nn.ReLU(True),
            #Third transposed convolution
            nn.ConvTranspose2d(8,1,3,stride=2,padding=1,output_padding = 1)

        )

    #定义前向传播路径
    def forward(self,x):
        #Apply linear layers
        x = self.decoder_lin(x)
        #Unnflatten
        x = self.unflatten(x)
        #Apply transposed convolutions
        x = self.decoder_conv(x)
        #Apply a sigmoid to force the output to be between 0 and 1 (valid pixel valued)
        x = torch.sigmoid(x)
        return x



# =================================03定义VAE损失函数=================================
def vae_loss(recon_x, x, mu, log_var):
    """
    VAE的总损失函数

    参数：
    - recon_x: 重建的图像
    - x: 原始图像
    - mu: 编码分布的均值
    - log_var: 编码分布的对数方差

    返回：
    - loss: 总损失
    - recon_loss: 重建损失
    - kl_loss: KL散度损失
    """
    # 重建损失：使用二值交叉熵（适合图像像素值在[0,1]范围）
    recon_loss = F.binary_cross_entropy(recon_x, x, reduction='sum')

    # KL散度损失：KL[N(μ,σ²) || N(0,1)] = 0.5 * Σ(μ² + σ² - log(σ²) - 1)
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())

    # 总损失
    loss = recon_loss + kl_loss

    return loss, recon_loss, kl_loss


# =================================04构建完整VAE模型=================================
class VAE(nn.Module):
    """完整的变分自编码器"""

    def __init__(self, latent_dims):
        super(VAE, self).__init__()
        self.encoder = VariationalEncoder(latent_dims)
        self.decoder = Decoder(latent_dims)

    def forward(self, x):
        """
        前向传播：编码 -> 重参数化 -> 解码
        """
        x = x.to(device)

        # 编码
        z, mu, log_var = self.encoder(x)  # 正确：解包三个返回值

        # 解码
        recon = self.decoder(z)

        return recon, mu, log_var

    def generate(self, num_samples):
        """
        生成新样本
        """
        with torch.no_grad():
            z = torch.randn(num_samples, self.encoder.linear2.out_features).to(device)
            samples = self.decoder(z)
        return samples

    def reconstruct(self, x):
        """
        重建输入图像
        """
        with torch.no_grad():
            recon, _, _ = self.forward(x)
        return recon


# =================================05训练函数=================================
def train_epoch_vae(model, device, dataloader, optimizer, epoch):
    """
    训练一个epoch
    """
    model.train()
    train_loss = 0
    recon_loss_total = 0
    kl_loss_total = 0

    for batch_idx, (data, _) in enumerate(dataloader):
        data = data.to(device)
        optimizer.zero_grad()

        # 前向传播
        recon_batch, mu, log_var = model(data)

        # 计算损失
        loss, recon_loss, kl_loss = vae_loss(recon_batch, data, mu, log_var)

        # 反向传播
        loss.backward()
        optimizer.step()

        # 累计损失
        train_loss += loss.item()
        recon_loss_total += recon_loss.item()
        kl_loss_total += kl_loss.item()

        # 打印进度
        if batch_idx % 100 == 0:
            print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(dataloader.dataset)} '
                  f'({100. * batch_idx / len(dataloader):.0f}%)]\t'
                  f'Loss: {loss.item() / len(data):.6f}')

    avg_loss = train_loss / len(dataloader.dataset)
    avg_recon = recon_loss_total / len(dataloader.dataset)
    avg_kl = kl_loss_total / len(dataloader.dataset)

    return avg_loss, avg_recon, avg_kl


def test_epoch_vae(model, device, dataloader):
    """
    测试一个epoch
    """
    model.eval()
    test_loss = 0
    recon_loss_total = 0
    kl_loss_total = 0

    with torch.no_grad():
        for data, _ in dataloader:
            data = data.to(device)

            # 前向传播
            recon_batch, mu, log_var = model(data)

            # 计算损失
            loss, recon_loss, kl_loss = vae_loss(recon_batch, data, mu, log_var)

            test_loss += loss.item()
            recon_loss_total += recon_loss.item()
            kl_loss_total += kl_loss.item()

    avg_loss = test_loss / len(dataloader.dataset)
    avg_recon = recon_loss_total / len(dataloader.dataset)
    avg_kl = kl_loss_total / len(dataloader.dataset)

    return avg_loss, avg_recon, avg_kl


# =================================06训练主程序=================================
def train_vae(model, device, train_loader, valid_loader, optimizer, num_epochs=10):
    """
    训练VAE模型的主函数
    """
    history = {
        'train_loss': [],
        'train_recon': [],
        'train_kl': [],
        'val_loss': [],
        'val_recon': [],
        'val_kl': []
    }

    for epoch in range(1, num_epochs + 1):
        print(f'\n{"="*50}')
        print(f'Epoch {epoch}/{num_epochs}')
        print(f'{"="*50}')

        # 训练
        train_loss, train_recon, train_kl = train_epoch_vae(
            model, device, train_loader, optimizer, epoch
        )

        # 验证
        val_loss, val_recon, val_kl = test_epoch_vae(
            model, device, valid_loader
        )

        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_recon'].append(train_recon)
        history['train_kl'].append(train_kl)
        history['val_loss'].append(val_loss)
        history['val_recon'].append(val_recon)
        history['val_kl'].append(val_kl)

        # 打印结果
        print(f'\n====> Epoch {epoch}:')
        print(f'Train - Total Loss: {train_loss:.4f}, Recon: {train_recon:.4f}, KL: {train_kl:.4f}')
        print(f'Valid - Total Loss: {val_loss:.4f}, Recon: {val_recon:.4f}, KL: {val_kl:.4f}')

    return history


# =================================07可视化函数=================================
def plot_training_history(history):
    """
    绘制训练历史
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # 总损失
    axes[0].plot(history['train_loss'], label='Train', linewidth=2)
    axes[0].plot(history['val_loss'], label='Validation', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Total Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 重建损失
    axes[1].plot(history['train_recon'], label='Train', linewidth=2)
    axes[1].plot(history['val_recon'], label='Validation', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Reconstruction Loss')
    axes[1].set_title('Reconstruction Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # KL散度损失
    axes[2].plot(history['train_kl'], label='Train', linewidth=2)
    axes[2].plot(history['val_kl'], label='Validation', linewidth=2)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('KL Divergence')
    axes[2].set_title('KL Divergence')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_reconstruction_comparison(model, dataset, device, n=5):
    """
    绘制原始图像和重建图像的对比
    """
    model.eval()
    plt.figure(figsize=(15, 6))

    for i in range(n):
        # 原始图像
        ax = plt.subplot(2, n, i + 1)
        img = dataset[i][0].unsqueeze(0).to(device)
        plt.imshow(img.cpu().squeeze().numpy(), cmap='gray')
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == n // 2:
            ax.set_title('Original Images')

        # 重建图像
        ax = plt.subplot(2, n, i + 1 + n)
        with torch.no_grad():
            recon_img, _, _ = model(img)
        plt.imshow(recon_img.cpu().squeeze().numpy(), cmap='gray')
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == n // 2:
            ax.set_title('Reconstructed Images')

    plt.tight_layout()
    plt.show()


def plot_latent_space(model, dataloader, device):
    """
    可视化潜在空间（2D）
    """
    model.eval()
    latent_points = []
    labels_list = []

    with torch.no_grad():
        for data, labels in dataloader:
            data = data.to(device)
            # 编码得到均值和方差
            x = F.relu(model.encoder.conv1(data))
            x = F.relu(model.encoder.batch2(model.encoder.conv2(x)))
            x = F.relu(model.encoder.conv3(x))
            x = torch.flatten(x, start_dim=1)
            x = F.relu(model.encoder.linear1(x))
            mu = model.encoder.linear2(x)

            latent_points.append(mu.cpu().numpy())
            labels_list.append(labels.numpy())

    latent_points = np.concatenate(latent_points, axis=0)
    labels_list = np.concatenate(labels_list, axis=0)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(latent_points[:, 0], latent_points[:, 1],
                         c=labels_list, cmap='tab10', alpha=0.6, s=5)
    plt.colorbar(scatter, label='Digit Label')
    plt.xlabel('Latent Dimension 1')
    plt.ylabel('Latent Dimension 2')
    plt.title('VAE Latent Space Visualization')
    plt.grid(True, alpha=0.3)
    plt.show()

    return latent_points, labels_list


def plot_latent_space_interpolation(model, device, start_img, end_img, n_steps=10):
    """
    可视化潜在空间的插值
    """
    model.eval()

    with torch.no_grad():
        # 编码起始和结束图像，获取均值（而不是采样值）
        start_z, start_mu, _ = model.encoder(start_img.unsqueeze(0).to(device))
        end_z, end_mu, _ = model.encoder(end_img.unsqueeze(0).to(device))

        # 使用均值进行插值
        alphas = np.linspace(0, 1, n_steps)
        interpolated_images = []

        for alpha in alphas:
            # 在 mu 空间插值
            z_interp = (1 - alpha) * start_mu + alpha * end_mu
            img_interp = model.decoder(z_interp)
            interpolated_images.append(img_interp.cpu().squeeze().numpy())

    # 可视化插值结果
    fig, axes = plt.subplots(1, n_steps, figsize=(20, 3))
    for i, img in enumerate(interpolated_images):
        axes[i].imshow(img, cmap='gray')
        axes[i].axis('off')
        if i == 0:
            axes[i].set_title('Start')
        elif i == n_steps - 1:
            axes[i].set_title('End')

    plt.suptitle('Latent Space Interpolation (using mu)')
    plt.tight_layout()
    plt.show()


def generate_and_visualize(model, device, num_samples=25):
    """
    生成并可视化新样本
    """
    model.eval()
    with torch.no_grad():
        samples = model.generate(num_samples)

    # 计算网格尺寸
    grid_size = int(np.ceil(np.sqrt(num_samples)))

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        if i < num_samples:
            ax.imshow(samples[i].cpu().squeeze().numpy(), cmap='gray')
        ax.axis('off')

    plt.suptitle('Generated Samples from VAE')
    plt.tight_layout()
    plt.show()


# =================================08主程序=================================
if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    print("="*60)
    print("VAE Training Script")
    print("="*60)
    print(f"Device: {device}")
    print(f"Random Seed: {random_seed}")
    print(f"Learning Rate: {learning_rate}")
    print(f"Number of Epochs: {num_epoch}")
    print(f"Batch Size: {batch_size}")
    print("="*60)

    # 加载数据
    print("\n[1/6] Loading data...")
    train_dataset = datasets.FashionMNIST(
        root='./data', train=True,
        transform=transforms.ToTensor(), download=True
    )
    test_dataset = datasets.FashionMNIST(
        root='./data', train=False,
        transform=transforms.ToTensor()
    )

    # 划分训练集和验证集
    m = len(train_dataset)
    train_data, val_data = random_split(
        train_dataset, [int(m - m*0.2), int(m*0.2)]
    )

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(val_data, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    print(f"Train samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")
    print(f"Test samples: {len(test_dataset)}")

    # 创建模型
    print("\n[2/6] Creating model...")
    latent_dim = 2  # 使用2维潜空间便于可视化
    model = VAE(latent_dim).to(device)

    # 打印模型结构
    print("\nModel Architecture:")
    print(f"Encoder: Conv layers -> {32*3*3} -> 128 -> {latent_dim}")
    print(f"Decoder: {latent_dim} -> 128 -> {32*3*3} -> ConvTranspose layers")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 定义优化器
    print("\n[3/6] Setting up optimizer...")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)

    # 训练模型
    print("\n[4/6] Training model...")
    start_time = time.time()
    history = train_vae(model, device, train_loader, valid_loader, optimizer, num_epoch)
    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.2f} seconds")

    # 测试模型
    print("\n[5/6] Testing model...")
    test_loss, test_recon, test_kl = test_epoch_vae(model, device, test_loader)
    print(f"Test Results:")
    print(f"  Total Loss: {test_loss:.4f}")
    print(f"  Reconstruction Loss: {test_recon:.4f}")
    print(f"  KL Divergence: {test_kl:.4f}")

    # 可视化结果
    print("\n[6/6] Visualizing results...")

    # 1. 绘制训练历史
    plot_training_history(history)

    # 2. 绘制重建对比
    plot_reconstruction_comparison(model, test_dataset, device, n=5)

    # 3. 可视化潜在空间
    plot_latent_space(model, test_loader, device)

    # 4. 生成新样本
    generate_and_visualize(model, device, num_samples=25)

    # 5. 潜空间插值演示
    # 获取两个不同的测试样本
    img1 = test_dataset[0][0].to(device)
    img2 = test_dataset[500][0].to(device)
    plot_latent_space_interpolation(model, device, img1, img2, n_steps=10)

    # 保存模型
    print("\nSaving model...")
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'history': history,
        'latent_dim': latent_dim,
        'test_loss': test_loss
    }, 'vae_fashion_mnist.pth')
    print("Model saved as 'vae_fashion_mnist.pth'")

    print("\n" + "="*60)
    print("Training completed successfully!")
    print("="*60)