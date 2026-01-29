import argparse
import torch
import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import data_loader.data_loaders as module_data
import model.loss as module_loss
import model.metric as module_metric
import model.model as module_arch
from parse_config import ConfigParser


def main(config, save_images=False):
    logger = config.get_logger('test')

    # Data Loader 초기화
    data_loader_args = config['data_loader']['args']
    data_loader_args['training'] = False  
    data_loader_args['shuffle'] = False
    
    # 클래스 로드, 인스턴스
    data_loader_class = getattr(module_data, config['data_loader']['type'])
    data_loader = data_loader_class(**data_loader_args)

    # 모델 초기화
    model = config.init_obj('arch', module_arch)
    logger.info(model)

    # 손실 함수 및 평가 지표 함수 로드
    loss_fn = getattr(module_loss, config['loss'])
    metric_fns = [getattr(module_metric, met) for met in config['metrics']]

    logger.info('Loading checkpoint: {} ...'.format(config.resume))
    checkpoint = torch.load(config.resume, map_location='cpu', weights_only=False)
    state_dict = checkpoint['state_dict']
    if config['n_gpu'] > 1:
        model = torch.nn.DataParallel(model)
    model.load_state_dict(state_dict)

    # 모델 준비
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    # 결과 저장 디렉토리 생성
    result_dir = os.path.join('saved', 'results', config['name'], 'reconstruction')
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    total_loss = 0.0
    total_metrics = torch.zeros(len(metric_fns))

    # 누적 변수
    good_loss = 0.0
    good_metrics = torch.zeros(len(metric_fns))
    good_count = 0

    bad_loss = 0.0
    bad_metrics = torch.zeros(len(metric_fns))
    bad_count = 0
    
    # 파일별 손실 저장 
    # Structure: {filename: {'losses': [], 'label': str}}
    file_stats = {}
    
    sample_idx = 0

    with torch.no_grad():
        for i, (data, target, filenames) in enumerate(tqdm(data_loader)):
            data, target = data.to(device), target.to(device)
            output = model(data)

            # 손실, 평가 지표 
            loss = loss_fn(output, data)
            batch_size = data.shape[0]
            total_loss += loss.item() * batch_size
            for i, metric in enumerate(metric_fns):
                total_metrics[i] += metric(output, data) * batch_size

            # Per-sample processing
            data_np = data.cpu().numpy()
            output_np = output.cpu().numpy()
            target_np = target.cpu().numpy()
            
            for j in range(batch_size):
                original = data_np[j]
                reconstructed = output_np[j]
                label_val = target_np[j]
                filename = filenames[j]
                label_str = "Good" if label_val == 0 else "Bad"
                
                # MSE
                mse = np.mean((original - reconstructed) ** 2)
                
                # Store stats
                if filename not in file_stats:
                    file_stats[filename] = {'losses': [], 'label': label_str}
                file_stats[filename]['losses'].append(mse)

                # Visualization
                if save_images:
                    fig, axes = plt.subplots(3, 1, figsize=(10, 10))
                    
                    fig.suptitle(f'Sample {sample_idx} ({label_str}) - MSE: {mse:.7f}\nFile: {filename}')
                    
                    for k in range(3): # 3 channels
                        axes[k].plot(original[:, k], label='Original', color='blue', alpha=0.6)
                        axes[k].plot(reconstructed[:, k], label='Reconstructed', color='red', alpha=0.6, linestyle='--')
                        axes[k].set_ylabel(f'Axis {k}')
                        axes[k].legend()
                    
                    plt.tight_layout()
                    save_path = os.path.join(result_dir, f'seq_{sample_idx:05d}_{label_str}.png')
                    plt.savefig(save_path)
                    plt.close(fig)
                
                sample_idx += 1

            # Separate by label (0: good, 1: bad)
            good_idx = (target == 0).nonzero(as_tuple=True)[0]
            bad_idx = (target == 1).nonzero(as_tuple=True)[0]

            if len(good_idx) > 0:
                g_out = output[good_idx]
                g_data = data[good_idx]
                good_loss += loss_fn(g_out, g_data).item() * len(good_idx)
                for i, metric in enumerate(metric_fns):
                    good_metrics[i] += metric(g_out, g_data) * len(good_idx)
                good_count += len(good_idx)

            if len(bad_idx) > 0:
                b_out = output[bad_idx]
                b_data = data[bad_idx]
                bad_loss += loss_fn(b_out, b_data).item() * len(bad_idx)
                for i, metric in enumerate(metric_fns):
                    bad_metrics[i] += metric(b_out, b_data) * len(bad_idx)
                bad_count += len(bad_idx)

    n_samples = len(data_loader.sampler)
    log = {'loss': round(total_loss / n_samples, 10)}
    log.update({
        met.__name__: round(total_metrics[i].item() / n_samples, 10) for i, met in enumerate(metric_fns)
    })

    if good_count > 0:
        log.update({'good_loss': round(good_loss / good_count, 10)})
        log.update({
            'good_' + met.__name__: round(good_metrics[i].item() / good_count, 10) for i, met in enumerate(metric_fns)
        })
    
    if bad_count > 0:
        log.update({'bad_loss': round(bad_loss / bad_count, 10)})
        log.update({
            'bad_' + met.__name__: round(bad_metrics[i].item() / bad_count, 10) for i, met in enumerate(metric_fns)
        })

    logger.info(log)

    # Save file stats
    import csv
    file_stats_path = os.path.join(result_dir, 'file_reconstruction_stats.csv')
    with open(file_stats_path, 'w', newline='') as csvfile:
        fieldnames = ['filename', 'label', 'mean_mse', 'min_mse', 'max_mse', 'std_mse', 'num_windows', 'all_mses']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for filename, stats in file_stats.items():
            losses = stats['losses']
            writer.writerow({
                'filename': filename,
                'label': stats['label'],
                'mean_mse': np.mean(losses),
                'min_mse': np.min(losses),
                'max_mse': np.max(losses),
                'std_mse': np.std(losses),
                'num_windows': len(losses),
                'all_mses': str(losses)
            })
    logger.info(f"File reconstruction stats saved to {file_stats_path}")


if __name__ == '__main__':
    args = argparse.ArgumentParser(description='PyTorch Template')
    args.add_argument('-c', '--config', default=None, type=str,
                      help='config file path (default: None)')
    args.add_argument('-r', '--resume', default=None, type=str,
                      help='path to latest checkpoint (default: None)')
    args.add_argument('-d', '--device', default=None, type=str,
                      help='indices of GPUs to enable (default: all)')
    args.add_argument('-i','--save_images', action='store_true',
                      help='Save reconstruction images')

    config = ConfigParser.from_args(args)
    args_parsed = args.parse_args()
    main(config, save_images=args_parsed.save_images)
