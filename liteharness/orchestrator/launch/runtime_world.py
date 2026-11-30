"""Headless observer contract for the RL/evaluation runtime."""


def add_world_options(parser):
    parser.add_argument('--world-view', choices=('off',), default='off',
                        help='RL/evaluation runs are headless')
    parser.add_argument('--world-port', type=int, default=0, help='reserved')
    parser.add_argument('--world-browser', choices=('off',), default='off', help='reserved')
    parser.add_argument('--world-public-url', default=None, help='reserved')


def observer_factory(args, *, enabled=False):
    if getattr(args, 'world_view', 'off') != 'off' or getattr(args, 'world_public_url', None):
        raise ValueError('Live browser viewing is outside the RL/evaluation runtime')
    return None


def watch_observer(args):
    return observer_factory(args)
