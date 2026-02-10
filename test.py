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
    # 파일별 윈도우 데이터 저장 (이미지 생성용)
    # Structure: {filename: {'windows': [(original, reconstructed, mse), ...], 'label': str}}
    file_windows = {}

    with torch.no_grad():
        for batch_idx, (data, target, filenames) in enumerate(tqdm(data_loader)):
            data, target = data.to(device), target.to(device)
            output = model(data)

            # 손실, 평가 지표
            loss = loss_fn(output, data)
            batch_size = data.shape[0]
            total_loss += loss.item() * batch_size
            for m_idx, metric in enumerate(metric_fns):
                total_metrics[m_idx] += metric(output, data) * batch_size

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

                # 파일별 윈도우 데이터 수집
                if save_images:
                    if filename not in file_windows:
                        file_windows[filename] = {'windows': [], 'label': label_str}
                    file_windows[filename]['windows'].append((original, reconstructed, mse))

            # Separate by label (0: good, 1: bad)
            good_idx = (target == 0).nonzero(as_tuple=True)[0]
            bad_idx = (target == 1).nonzero(as_tuple=True)[0]

            if len(good_idx) > 0:
                g_out = output[good_idx]
                g_data = data[good_idx]
                good_loss += loss_fn(g_out, g_data).item() * len(good_idx)
                for m_idx, metric in enumerate(metric_fns):
                    good_metrics[m_idx] += metric(g_out, g_data) * len(good_idx)
                good_count += len(good_idx)

            if len(bad_idx) > 0:
                b_out = output[bad_idx]
                b_data = data[bad_idx]
                bad_loss += loss_fn(b_out, b_data).item() * len(bad_idx)
                for m_idx, metric in enumerate(metric_fns):
                    bad_metrics[m_idx] += metric(b_out, b_data) * len(bad_idx)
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

    # 파일별 이상 윈도우 시각화
    if save_images and file_windows:
        # 이상 판정 임계값: good 파일의 윈도우 MSE mean + 2*std
        good_mses = []
        for fdata in file_windows.values():
            if fdata['label'] == 'Good':
                good_mses.extend([w[2] for w in fdata['windows']])

        if good_mses:
            threshold = np.mean(good_mses) + 2 * np.std(good_mses)
        else:
            all_mses = [w[2] for fdata in file_windows.values() for w in fdata['windows']]
            threshold = np.mean(all_mses) + 2 * np.std(all_mses)

        logger.info(f"Anomaly threshold (good mean + 2*std): {threshold:.7f}")

        window_size = data_loader_args['window_size']
        stride = data_loader_args.get('stride', 0)
        actual_stride = stride if stride > 0 else window_size

        for filename, fdata in tqdm(file_windows.items(), desc="Saving per-file images"):
            windows = fdata['windows']
            label = fdata['label']
            n_windows = len(windows)

            # 윈도우를 이어붙여 전체 시계열 복원
            total_len = (n_windows - 1) * actual_stride + window_size
            full_original = np.zeros((total_len, 3))
            full_reconstructed = np.zeros((total_len, 3))
            overlap_count = np.zeros((total_len, 1))

            window_mses = []
            for w_idx, (orig, recon, mse_val) in enumerate(windows):
                start = w_idx * actual_stride
                end = start + window_size
                full_original[start:end] += orig
                full_reconstructed[start:end] += recon
                overlap_count[start:end] += 1
                window_mses.append(mse_val)

            full_original /= overlap_count
            full_reconstructed /= overlap_count

            window_mses = np.array(window_mses)
            anomalous = window_mses > threshold
            anomaly_count = int(np.sum(anomalous))
            file_mean_mse = np.mean(window_mses)

            # 그래프 생성: 3축 시계열 + MSE 바 차트
            fig, axes = plt.subplots(4, 1, figsize=(16, 12),
                                     gridspec_kw={'height_ratios': [1, 1, 1, 0.8]})
            fig.suptitle(
                f'{filename} [{label}]\n'
                f'Mean MSE: {file_mean_mse:.6f} | Threshold: {threshold:.6f} | '
                f'Anomalous Windows: {anomaly_count}/{n_windows}',
                fontsize=11
            )

            axis_labels = ['X-axis', 'Y-axis', 'Z-axis']
            time_axis = np.arange(total_len)

            for k in range(3):
                axes[k].plot(time_axis, full_original[:, k],
                             color='blue', alpha=0.7, linewidth=0.5, label='Original')
                axes[k].plot(time_axis, full_reconstructed[:, k],
                             color='green', alpha=0.5, linewidth=0.5, label='Reconstructed')
                # 이상 윈도우 영역 표시
                for w_idx in range(n_windows):
                    if anomalous[w_idx]:
                        w_start = w_idx * actual_stride
                        w_end = w_start + window_size
                        axes[k].axvspan(w_start, w_end, alpha=0.15, color='red')
                axes[k].set_ylabel(axis_labels[k])
                if k == 0:
                    axes[k].legend(loc='upper right')

            # 윈도우별 MSE 바 차트
            bar_colors = ['red' if a else 'steelblue' for a in anomalous]
            axes[3].bar(np.arange(n_windows), window_mses, color=bar_colors, alpha=0.7)
            axes[3].axhline(y=threshold, color='red', linestyle='--', linewidth=1,
                            label=f'Threshold: {threshold:.6f}')
            axes[3].set_xlabel('Window Index')
            axes[3].set_ylabel('MSE')
            axes[3].legend(loc='upper right')

            plt.tight_layout()
            safe_name = filename.replace('/', '_').replace('\\', '_').replace('.', '_')
            save_path = os.path.join(result_dir, f'{safe_name}_{label}.png')
            plt.savefig(save_path, dpi=150)
            plt.close(fig)

        logger.info(f"Per-file reconstruction images saved to {result_dir}")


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
