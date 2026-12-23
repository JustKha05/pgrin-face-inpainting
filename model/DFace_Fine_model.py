import torch

from util import task
from .base_model import BaseModel_Fine
from . import network, base_function_dface, external_function_dface
from . import DFace_network
import itertools
from .loss import AdversarialLoss, PerceptualLoss, StyleLoss


class DFace_Fine(BaseModel_Fine):
    """This class implements the pluralistic image completion, for 256*256 resolution image inpainting"""
    def name(self):
        return "Pluralistic Image Completion"

    @staticmethod
    def modify_options(parser, is_train=True):
        """Add new options and rewrite default values for existing options"""
        parser.add_argument('--output_scale', type=int, default=4, help='# of number of the output scale')
        if is_train:
            parser.add_argument('--train_paths', type=str, default='two', help='training strategies with one path or two paths')
            parser.add_argument('--lambda_kl', type=float, default=20.0, help='weight for kl divergence loss')
            parser.add_argument('--lambda_per', type=float, default=1, help='weight for image reconstruction loss')
            parser.add_argument('--lambda_l1', type=float, default=1, help='weight for kl divergence loss')
            parser.add_argument('--lambda_hole', type=float, default=0.0)
            parser.add_argument('--lambda_g', type=float, default=0.1, help='weight for generation loss')
            parser.add_argument('--lambda_sty', type=float, default=250, help='weight for generation loss')

        return parser

    def __init__(self, opt, model_coarse):
        """Initial the pluralistic model"""
        BaseModel_Fine.__init__(self, opt)

        self.model_coarse = model_coarse

        for net in [
            self.model_coarse.net_E,
            self.model_coarse.net_G,
            self.model_coarse.net_D
        ]:
            for param in net.parameters():
                param.requires_grad = False

        self.loss_names = ['kl_g', 'app_g', 'ad_g', 'img_d', 'per', 'sty']
        self.visual_names = ['img_m', 'img_truth', 'coarse_result', 'img_out', 'img_g']
        self.value_names = ['u_m', 'sigma_m', 'u_post', 'sigma_post', 'u_prior', 'sigma_prior']
        self.model_names = ['E', 'G', 'D']
        self.distribution = []

        # define the inpainting model
        self.net_E = DFace_network.define_e(gpu_ids=opt.gpu_ids)
        self.net_G = DFace_network.define_g(gpu_ids=opt.gpu_ids)
        # define the discriminator model
        self.net_D = DFace_network.define_d(gpu_ids=opt.gpu_ids)

        if self.isTrain:
            # define the loss functions
            self.GANloss = AdversarialLoss(type='nsgan').to(next(self.net_G.parameters()).device)
            self.L1loss = torch.nn.L1Loss()
            self.per = PerceptualLoss().to(next(self.net_G.parameters()).device)
            self.sty = StyleLoss().to(next(self.net_G.parameters()).device)
            # define the optimizer
            self.optimizer_G = torch.optim.Adam(
                itertools.chain(filter(lambda p: p.requires_grad, self.net_G.parameters()), filter(lambda p: p.requires_grad, self.net_E.parameters())), lr=opt.lr, betas=(opt.beta1, opt.beta2))
            self.optimizer_D = torch.optim.AdamW(itertools.chain(filter(lambda p: p.requires_grad, self.net_D.parameters())),lr=opt.lr, betas=(opt.beta1, opt.beta2))
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)
        # load the pretrained model and schedulers
        self.setup(opt)

    def set_input(self, input, epoch=0):
        """Unpack input data from the data loader and perform necessary pre-process steps"""
        self.input = input
        self.image_paths = self.input['img_path']
        self.img = input['img']
        self.mask = 1 - input['mask']

        if len(self.gpu_ids) > 0:
            self.img = self.img.cuda(self.gpu_ids[0])
            self.mask = self.mask.cuda(self.gpu_ids[0])

        self.img_truth = self.img * 2 - 1

        self.img_m = self.mask * self.img_truth

    @torch.no_grad()
    def test(self):
        self.save_results(self.img_truth, data_name='truth')
        self.save_results(self.img_m, data_name='mask')
        for i in range(self.opt.nsampling):
            self.forward()
            self.save_results(self.img_out, i, data_name='out')

    def get_distribution(self, distributions):
        """Calculate encoder distribution for img_m, img_c"""
        # get distribution
        sum_valid = (torch.mean(self.mask.view(self.mask.size(0), -1), dim=1) - 1e-5).view(-1, 1, 1, 1)
        m_sigma = 1 / (1 + ((sum_valid - 0.8) * 8).exp_())
        p_distribution, kl_g = 0, 0
        self.distribution = []
        for distribution in distributions:
            p_mu, p_sigma = distribution

            m_distribution = torch.distributions.Normal(torch.zeros_like(p_mu), m_sigma * torch.ones_like(p_sigma))

            p_distribution = torch.distributions.Normal(p_mu, p_sigma)

            kl_g += torch.distributions.kl_divergence(m_distribution, p_distribution)
            self.distribution.append([torch.zeros_like(p_mu), m_sigma * torch.ones_like(p_sigma), p_mu, p_sigma])

        return p_distribution, kl_g

    def forward(self):
        # 1. Run pretrained Coarse
        with torch.no_grad():
            self.model_coarse.set_input(self.input)
            self.model_coarse.forward()

        # 2. Get Coarse prediction
        self.coarse_result = self.model_coarse.img_out

        # 3. Fine Encoder
        distributions, f = self.net_E(
            self.coarse_result,
            self.mask
        )

        # 4. Calculate latent distribution
        p_distribution, self.kl_g = self.get_distribution(distributions)

        # 5. Sample latent vector
        z = p_distribution.mean if self.opt.fine_mean else p_distribution.rsample()

        # 6. Fine Generator
        self.img_g = self.net_G(z, f)

        # 7. Composite output
        self.img_out = (
                self.img_g * (1 - self.mask)
                + self.img_truth * self.mask
        )

    def backward_D_basic(self, netD, real, fake):
        """Calculate GAN loss for the discriminator"""
        # Real
        D_real, _ = netD(real)
        # fake
        D_fake, _ = netD(fake.detach())
        # loss for discriminator
        D_loss = (self.GANloss(D_real, True, True) + self.GANloss(D_fake, False, True)) / 2

        D_loss.backward()

        return D_loss

    def backward_D(self):
        """Calculate the GAN loss for the discriminators"""
        base_function_dface._unfreeze(self.net_D)
        self.loss_img_d = self.backward_D_basic(self.net_D, self.img_truth, self.img_g)

    def backward_G(self):
        """Calculate training loss for the generator"""
        # encoder kl loss
        self.loss_kl_g = self.kl_g.mean() * self.opt.lambda_kl

        # generator adversarial loss
        base_function_dface._freeze(self.net_D)
        # g loss fake
        D_fake, _ = self.net_D(self.img_g)

        self.loss_ad_g = self.GANloss(D_fake, True, False) * self.opt.lambda_g

        hole = 1 - self.mask
        hole_l1 = ((self.img_truth - self.img_g).abs() * hole).sum() / hole.sum().clamp_min(1)
        self.loss_app_g = self.L1loss(self.img_truth, self.img_g) * self.opt.lambda_l1 + hole_l1 * self.opt.lambda_hole
        self.loss_per = self.per(self.img_g, self.img_truth) * self.opt.lambda_per
        self.loss_sty = self.sty(self.img_truth * (1 - self.mask), self.img_g * (1 - self.mask)) * self.opt.lambda_sty

        totalG_loss = self.loss_app_g + self.loss_per + self.loss_sty + self.loss_ad_g + self.loss_kl_g

        totalG_loss.backward()

    def optimize_parameters(self):
        """update network weights"""
        # compute the image completion results
        self.forward()
        # optimize the discrinimator network parameters
        self.optimizer_D.zero_grad()
        self.backward_D()
        self.optimizer_D.step()
        # optimize the completion network parameters
        self.optimizer_G.zero_grad()
        self.backward_G()
        self.optimizer_G.step()
