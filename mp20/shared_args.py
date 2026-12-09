import argparse
from math import inf


def _arg_to_bool(arg):
    # Convert argument to boolean

    if type(arg) is bool:
        # If argument is bool, just return it
        return arg

    elif type(arg) is str:
        # If string, convert to true/false
        arg = arg.lower()
        if arg in ['true', 't', '1']:
            return True
        elif arg in ['false', 'f', '0']:
            return False
        else:
            raise ValueError('Could not parse a True/False boolean')
    else:
        raise ValueError('Input must be boolean or string! {}'.format(type(arg)))


class BoolArg(argparse.Action):
    """
    Take an argparse argument that is either a boolean or a string and return a boolean.
    """
    def __init__(self, default=None, nargs=None, *args, **kwargs):
        if nargs is not None:
            raise ValueError("nargs not allowed")

        # Set default
        if default is None:
            raise ValueError("Default must be set!")

        default = _arg_to_bool(default)

        super().__init__(*args, default=default, nargs='?', **kwargs)

    def __call__(self, parser, namespace, argstring, option_string):

        if argstring is not None:
            # If called with an argument, convert to bool
            argval = _arg_to_bool(argstring)
        else:
            # BoolArg will invert default option
            argval = True

        setattr(namespace, self.dest, argval)


def setup_shared_args(parser):
    """
    Sets up the argparse object for the mp20 dataset
    
    Parameters 
    ----------
    parser : :class:`argparse.ArgumentParser`
        Argument Parser with arguments.
    
    Parameters 
    ----------
    parser : :class:`argparse.ArgumentParser`
        The same Argument Parser, now with more arguments.
    """
    # Optimizer options
    parser.add_argument('--num-epoch', type=int, default=255, metavar='N',
                        help='number of epochs to train (default: 511)')
    parser.add_argument('--batch-size', '-bs', type=int, default=25, metavar='N',
                        help='Mini-batch size (default: 25)')
    parser.add_argument('--alpha', type=float, default=0.9, metavar='N',
                        help='Value of alpha to use for exponential moving average of training loss. (default: 0.9)')

    parser.add_argument('--weight-decay', type=float, default=0, metavar='N',
                        help='Set the weight decay used in optimizer (default: 0)')
    parser.add_argument('--cutoff-decay', type=float, default=0, metavar='N',
                        help='Set the weight decay used in optimizer for learnable radial cutoffs (default: 0)')
    parser.add_argument('--lr-init', type=float, default=1e-3, metavar='N',
                        help='Initial learning rate (default: 1e-3)')
    parser.add_argument('--lr-final', type=float, default=1e-5, metavar='N',
                        help='Final (held) learning rate (default: 1e-5)')
    parser.add_argument('--lr-decay', type=int, default=inf, metavar='N',
                        help='Timescale over which to decay the learning rate (default: inf)')
    parser.add_argument('--lr-decay-type', type=str, default='cos', metavar='str',
                        help='Type of learning rate decay. (cos | linear | exponential | pow | restart) (default: cos)')
    parser.add_argument('--lr-minibatch', '--lr-mb', action=BoolArg, default=True,
                        help='Decay learning rate every minibatch instead of epoch.')
    parser.add_argument('--sgd-restart', type=int, default=-1, metavar='int',
                        help='Restart SGD optimizer every (lr_decay)^p epochs, where p=sgd_restart. (-1 to disable) (default: -1)')

    parser.add_argument('--optim', type=str, default='amsgrad', metavar='str',
                        help='Set optimizer. (SGD, AMSgrad, Adam, RMSprop)')

    # Dataloader and randomness options
    parser.add_argument('--shuffle', action=BoolArg, default=True,
                        help='Shuffle minibatches.')
    parser.add_argument('--seed', type=int, default=1, metavar='N',
                        help='Set random number seed. Set to -1 to set based upon clock.')

    # Saving and logging options
    parser.add_argument('--save', action=BoolArg, default=True,
                        help='Save checkpoint after each epoch. (default: True)')
    parser.add_argument('--load', action=BoolArg, default=False,
                        help='Load from previous checkpoint. (default: False)')

    parser.add_argument('--test', action=BoolArg, default=True,
                        help='Perform automated network testing. (Default: True)')

    parser.add_argument('--log-level', type=str, default='info',
                        help='Logging level to output')

    parser.add_argument('--textlog', action=BoolArg, default=True,
                        help='Log a summary of each mini-batch to a text file.')

    parser.add_argument('--predict', action=BoolArg, default=True,
                        help='Save predictions. (default)')

    ### Arguments for files to save things to
    # Job prefix is used to name checkpoint/best file
    parser.add_argument('--prefix', '--jobname', type=str, default='nosave',
                        help='Prefix to set load, save, and logfile. (default: nosave)')

    # Allow to manually specify file to load
    parser.add_argument('--loadfile', type=str, default='',
                        help='Set checkpoint file to load. Leave empty to auto-generate from prefix. (default: (empty))')
    # Filename to save model checkpoint to
    parser.add_argument('--checkfile', type=str, default='',
                        help='Set checkpoint file to save checkpoints to. Leave empty to auto-generate from prefix. (default: (empty))')
    # Filename to best model checkpoint to
    parser.add_argument('--bestfile', type=str, default='',
                        help='Set checkpoint file to best model to. Leave empty to auto-generate from prefix. (default: (empty))')
    # Filename to save logging information to
    parser.add_argument('--logfile', type=str, default='',
                        help='Duplicate logging.info output to logfile. Set to empty string to generate from prefix. (default: (empty))')
    # Filename to save predictions to
    parser.add_argument('--predictfile', type=str, default='',
                        help='Save predictions to file. Set to empty string to generate from prefix. (default: (empty))')

    # Working directory to place all files
    parser.add_argument('--workdir', type=str, default='./',
                        help='Working directory as a default location for all files. (default: ./)')
    # Directory to place logging information
    parser.add_argument('--logdir', type=str, default='log/',
                        help='Directory to place log and savefiles. (default: log/)')
    # Directory to place saved models
    parser.add_argument('--modeldir', type=str, default='model/',
                        help='Directory to place log and savefiles. (default: model/)')
    # Directory to place model predictions
    parser.add_argument('--predictdir', type=str, default='predict/',
                        help='Directory to place log and savefiles. (default: predict/)')
    # # Directory to read and save data from
    # parser.add_argument('--datadir', type=str, default='mp20/temp',
    #                     help='Directory to look up data from. (default: data/)')

    # Dataset options
    parser.add_argument('--num_train', type=int, default=27138, metavar='N',
                        help='Number of samples to train on')
    parser.add_argument('--num_val', type=int, default=9046, metavar='N',
                        help='Number of validation samples to use')
    parser.add_argument('--num_test', type=int, default=-1, metavar='N',
                        help='Number of test samples to use. Set to -1 to use entire dataset. (default: -1)')

    parser.add_argument('--force-download', action=BoolArg, default=False,
                        help='Force download and processing of dataset.')

    # Computation options
    parser.add_argument('--cuda', dest='cuda', action='store_true',
                        help='Use CUDA (default)')
    # parser.add_argument('--no-cuda', '--cpu', dest='cuda', action='store_false',
    #                     help='Use CPU')
    parser.set_defaults(cuda=True)

    parser.add_argument('--float', dest='dtype', action='store_const', const='float',
                        help='Use floats.')
    parser.add_argument('--double', dest='dtype', action='store_const', const='double',
                        help='Use doubles.')
    parser.set_defaults(dtype='float')

    parser.add_argument('--num-workers', type=int, default=8,
                        help='Set number of workers in dataloader. (Default: 1)')
    
    parser.add_argument("--device", type=str, default="cuda:0", help="device for the model")
    parser.add_argument("--dtype", type=str, default="float32", help="dtype for the model")

    # Model options
    parser.add_argument('--num-cg-levels', type=int, default=4, metavar='N',
                        help='Number of CG levels (default: 4)')

    parser.add_argument('--maxl', nargs='*', type=int, default=[3], metavar='N',
                        help='Cutoff in CG operations (default: [3])')
    parser.add_argument('--max-sh', nargs='*', type=int, default=[3], metavar='N',
                        help='Number of spherical harmonic powers to use (default: [3])')
    parser.add_argument('--num-channels', nargs='*', type=int, default=[10], metavar='N',
                        help='Number of channels to allow after mixing (default: [10])')
    parser.add_argument('--level-gain', nargs='*', type=float, default=[10.], metavar='N',
                        help='Gain at each level (default: [10.])')

    parser.add_argument('--charge-power', type=int, default=2, metavar='N',
                        help='Maximum power to take in one-hot (default: 2)')

    parser.add_argument('--hard-cutoff', dest='hard_cut_rad',
                        type=float, default=1.73, nargs='*', metavar='N',
                        help='Radius of HARD cutoff in Angstroms (default: 1.73)')
    parser.add_argument('--soft-cutoff', dest='soft_cut_rad', type=float,
                        default=1.73, nargs='*', metavar='N',
                        help='Radius of SOFT cutoff in Angstroms (default: 1.73)')
    parser.add_argument('--soft-width', dest='soft_cut_width',
                        type=float, default=0.2, nargs='*', metavar='N',
                        help='Width of SOFT cutoff in Angstroms (default: 0.2)')
    parser.add_argument('--cutoff-type', '--cutoff', type=str, default=['learn'], nargs='*', metavar='str',
                        help='Types of cutoffs to include')

    parser.add_argument('--basis-set', '--krange', type=int, default=[3, 3], nargs=2, metavar='N',
                        help='Radial function basis set (m, n) size (default: [3, 3])')

    # TODO: Update(?)
    parser.add_argument('--weight-init', type=str, default='rand', metavar='str',
                        help='Weight initialization function to use (default: rand)')

    parser.add_argument('--input', type=str, default='linear',
                        help='Function to apply to process l0 input (linear | MPNN) default: linear')
    parser.add_argument('--num-mpnn-levels', type=int, default=1,
                        help='Number levels to use in input featurization MPNN. (default: 1)')
    parser.add_argument('--top', '--output', type=str, default='linear',
                        help='Top function to use (linear | PMLP) default: linear')

    parser.add_argument('--gaussian-mask', action='store_true',
                        help='Use gaussian mask instead of sigmoid mask.')

    parser.add_argument('--edge-cat', action='store_true',
                        help='Concatenate the scalars from different \ell in the dot-product-matrix part of the edge network.')
    parser.add_argument('--target', type=str, default='',
                        help='Learning target for a dataset (such as mp20) with multiple options.')

    parser.add_argument('--visualize', type=bool, default=False,
                        help='Visualize the generated structures. (default: False)')
    parser.add_argument('--save_dir', type=str, default='mp20/analyze_test/',
                        help='Directory to save the generated structures during analysis. (default: mp20/analyze)')
    parser.add_argument('--debug-atom-types', action=BoolArg, default=False,
                        help='Enable detailed atom-type sampling diagnostics.')
    parser.add_argument('--debug-atom-dir', type=str, default='',
                        help='Optional directory for atom-type debug outputs. Defaults to <save_dir>/atom_type_debug.')
    parser.add_argument('--disable-all-h-guard', action=BoolArg, default=False,
                        help='Disable the final decode-time all-H guard for atom types.')
    parser.add_argument('--all-h-guard-topk', type=int, default=4,
                        help='Top-k candidate width for the final all-H rescue search. Defaults to the existing atom-type repair top-k.')
    parser.add_argument('--all-h-guard-min-non-h', type=int, default=1,
                        help='Minimum number of non-H atoms enforced only when the raw final decode is all-H.')
    parser.add_argument('--atom-decode-mode', type=str, default='constrained_search',
                        choices=('constrained_search', 'raw_argmax'),
                        help='Final atom decode mode. raw_argmax is diagnostic-only and disables composition repair/all-H guard.')
    parser.add_argument('--atom-type-repair-topk', type=int, default=4,
                        help='Top-k candidate width for constrained final atom composition search.')
    parser.add_argument('--atom-type-max-replace-atoms', type=int, default=2,
                        help='Maximum high-entropy sites replaced during constrained final atom composition search.')
    parser.add_argument('--coord-noise-metric', dest='coord_noise_metric', type=str,
                        default='fractional', choices=('fractional', 'lattice'),
                        help='Coordinate diffusion metric: legacy fractional or lattice-aware Cartesian metric.')
    parser.add_argument('--lattice-aware-metric', action=BoolArg, default=False,
                        help='Boolean alias for --coord-noise-metric lattice. Defaults to legacy fractional.')
    parser.add_argument('--coord-score-parameterization', dest='coord_score_parameterization',
                        type=str, default='auto',
                        choices=('auto', 'sigma_score_f', 'sigma_precond_score_f'),
                        help='Coordinate score target: auto, raw sigma*score_f, or sigma*G^-1*score_f for lattice metric.')
    parser.add_argument('--coord-metric-debug', action=BoolArg, default=False,
                        help='Print limited diagnostics for the lattice-aware coordinate metric branch.')

    # Conditional lattice p(L | n). Defaults preserve the original p(L) path.
    parser.add_argument('--condition-lattice-on-n', action=BoolArg, default=False,
                        help='Condition diffusion_L lattice generation on unit-cell atom count.')
    parser.add_argument('--num-atom-embed-dim', type=int, default=32,
                        help='Embedding width for lattice atom-count conditioning.')
    parser.add_argument('--max-num-atoms', type=int, default=0,
                        help='Maximum atom-count embedding index; 0 uses dataset max_n_nodes.')

    # Pre-correction geometry diagnostics for the main sampling path.
    parser.add_argument('--diagnose-geometry-before-correction', action=BoolArg, default=False,
                        help='Collect and summarize geometry before the first repulsion/ZBL correction.')
    parser.add_argument('--geometry-diagnostics-output-dir', type=str, default='',
                        help='Output directory; defaults to <save_dir>/epoch_<n>/geometry_pre_correction.')
    parser.add_argument('--geometry-diagnostics-every-batch', action=BoolArg, default=False,
                        help='Also save/print diagnostics for each sampling round (current batch unit).')
    parser.add_argument('--save-pre-correction-geometry-npz', action=BoolArg, default=False,
                        help='Save padded raw lattice/frac_coords/num_atoms/atom_types arrays.')
    parser.add_argument('--geometry-diagnostics-train-csv', type=str, default='',
                        help='Optional MP-20 CSV for V/N conditional reference statistics.')
    parser.add_argument('--geometry-correction', action=BoolArg, default=True,
                        help='Enable final low-noise geometry correction during LF_wrap sampling.')
    parser.add_argument('--disable-geometry-correction', dest='geometry_correction',
                        action='store_false',
                        help='Disable final low-noise geometry correction; diagnostic ablation only.')
    parser.add_argument('--geometry-correction-mode', type=str, default='default',
                        choices=('default', 'zbl', 'interleaved_zbl_softZ', 'interleaved_zbl_softz',
                                 'interleaved_zbl_softz_hard'),
                        help='Final geometry correction strategy. default preserves the existing sampler; zbl applies post-decode ZBL relaxation; interleaved_zbl_softZ applies soft-Z ZBL during the last reverse steps.')
    parser.add_argument('--zbl-correction-inner-steps', type=int, default=20,
                        help='Number of small ZBL relaxation steps used when --geometry-correction-mode zbl.')
    parser.add_argument('--zbl-correction-step-size', type=float, default=1e-3,
                        help='ZBL relaxation step size in Cartesian space scaling units.')
    parser.add_argument('--zbl-correction-r-cut', type=float, default=0.8,
                        help='Pair-distance cutoff in Angstrom for post-decode ZBL relaxation.')
    parser.add_argument('--zbl-correction-force-clip', type=float, default=100.0,
                        help='Maximum per-atom ZBL force norm before applying a relaxation step.')
    parser.add_argument('--zbl-correction-max-step', type=float, default=0.02,
                        help='Maximum Cartesian displacement per atom per ZBL inner step in Angstrom.')
    parser.add_argument('--interleaved-zbl-steps', type=int, default=10,
                        help='Number of final reverse steps using interleaved soft-Z ZBL when --geometry-correction-mode interleaved_zbl_softZ.')
    parser.add_argument('--interleaved-zbl-step-size', type=float, default=1e-3,
                        help='Soft-Z interleaved ZBL relaxation step-size scaling.')
    parser.add_argument('--interleaved-zbl-r-cut', type=float, default=0.8,
                        help='Pair-distance cutoff in Angstrom for interleaved soft-Z ZBL.')
    parser.add_argument('--interleaved-zbl-force-clip', type=float, default=100.0,
                        help='Maximum per-atom force norm for interleaved soft-Z ZBL.')
    parser.add_argument('--interleaved-zbl-max-step', type=float, default=0.02,
                        help='Maximum Cartesian displacement per atom per interleaved soft-Z ZBL step in Angstrom.')
    parser.add_argument('--component-config-name', type=str, default='',
                        help='Optional component ablation config name written to run_config.json/metrics.json.')
    parser.add_argument('--sampling-config-path', type=str, default='',
                        help='Optional sampling config path recorded in run_config.json; not loaded by this entrypoint.')

    return parser
