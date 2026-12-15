"""Small non-ML worker used to verify CPU isolation and FIFO execution."""
import os


def run(context):
    values = context.job.config.runner_kwargs.get('values', [9, 3, 7, 1])
    return {'sorted_values': sorted(values), 'device': 'cpu',
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
