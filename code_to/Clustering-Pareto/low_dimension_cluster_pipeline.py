import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from numba.core.errors import NumbaWarning
import warnings

warnings.filterwarnings("ignore", category=NumbaWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from sklearn.decomposition import PCA
from sklearn.cluster import OPTICS, AffinityPropagation
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score, silhouette_score, fowlkes_mallows_score, calinski_harabasz_score, davies_bouldin_score
import math
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.manifold import TSNE
import umap
import hdbscan
import argparse, json
from itertools import product, combinations
import gc
from statsmodels.stats.multitest import multipletests
import hashlib
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

from sklearn.exceptions import ConvergenceWarning
from sksurv.util import Surv
from sksurv.compare import compare_survival

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

CLINICAL_DF = None
TUMOR_ID = None
HIGH_D_EMB = None

class SkipClusterParams(Exception):
    
def _parse_args():
    parser = argparse.ArgumentParser(
        description="Arguments needed for grid-search in hyperparameter space"
    )

    parser.add_argument(
        "--ids_path",
        type=Path,
        required=True,
        help='dataframe containing patient/tumor id'
    )

    parser.add_argument(
            "--emb_path",
            default='embedding_',
            type=Path,
            required=True,
            help='array containing patient/tumor embeddings'
        )
    
    parser.add_argument(
        '--min_n_cluster',
        type=int,
        required=True,
        help='minimum number of clusters desired for a tumor/patient partitioning'
    )

    parser.add_argument(
        '--max_n_cluster',
        type=int,
        required=True,
        help='maximum number of clusters desired for a tumor/patient partitioning'
    )

    parser.add_argument(
        "--survival_data",
        type=Path,
        required=True,
        help="Path to patient survival .txt file."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to pipeline JSON config file."
    )
    
    parser.add_argument(
        "--alpha",
        type=float,
        required=False,
        default= 0.05,
        help="Significance threshold for survival test."
    )

    parser.add_argument(
        "--perturbation_percent",
        type=float,
        required=False,
        default = 0.15,
        help="Percentage of data that will be deleted for robustness test"
    )
    parser.add_argument(
        "--perturbation_iteration",
        type=int,
        required=False,
        default = 50,
        help="Perturbation iteration for robustness test"
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        required=False,
        default=None,
        help="Directory where results will be saved."
    )

    parser.add_argument(
        "--max_workers",
        type=int,
        required=False,
        default=32,
        help="Number of processes"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        required=False,
        help="Enable verbose logging."
    )

    parser.add_argument(
        "--max_tasks_per_child",
        type=int,
        required=False,
        default=1000,
        help=" "
    )

    parser.add_argument(
        "--time_col",
        default='OS_MONTHS',
        type=str,
        required=False,
        help='Column name for survival time in months'
    )
    parser.add_argument(
        "--status_col",
        default='OS_STATUS',
        type=str,
        required=False,
        help='Column name for survival status (event/censored)'
    )
    parser.add_argument(
        "--clinical_id_col",
        default='PATIENT_ID',
        type=str,
        required=False,
        help='Column name for patient ID in the clinical data'
    )
    parser.add_argument(
        "--patient_id_col",
        default='patient_id',
        type=str,
        required=False,
        help='Column name for patient ID in the clustering output'
    )
    parser.add_argument(
        "--labels_col",
        default='labels',
        type=str,
        required=False,
        help='Column name for cluster labels'
    )
    
    parser.add_argument(
        "--min_n_per_cluster",#might change the naming here
        default=5,
        type=int,
        required=False,
        help='minimum cluster size to include cluster to the survival comparison'
    )
    parser.add_argument(
        "--p_adjust_method",
        default='fdr_bh',
        type=str,
        required=False,
        help='method to be used for multiple testing correction'
    )
    parser.add_argument(
        "--chunk_flush",
        default=5000,
        type=int,
        required=False,
        help='number of runs to process before flushing to disk'
    )

    parser.add_argument(
    "--keep_all_results",
    action="store_true",
    required=False,
    help='Save cluster labels for all clusterings, even those that fail the survival/size/noise filters'
    )   
    return parser.parse_args()

def _create_dir(dir_list):

    for folder_dir in dir_list:
        folder_dir.mkdir(parents=True, exist_ok=True)
        
def _prepare_output_dirs(output_dir):
    if output_dir is None:
        
        script_dir = Path(__file__).resolve().parent
        project_root = script_dir.parent
        output_dir = Path(project_root/"output")
        
    emb_dir = output_dir / "emb"
    plot_dir = output_dir / "plot"
    cluster_dir = output_dir / "cluster"
    survival_dir = output_dir / "survival"

    dir_list = [output_dir, emb_dir, plot_dir, cluster_dir, survival_dir]

    _create_dir(dir_list)

    return output_dir, emb_dir, plot_dir, cluster_dir, survival_dir

def _expand_specs(specs , config_path):       
    if isinstance(specs, dict):
        if specs['kind'] not in {'arange', 'linspace'}:
            raise ValueError(f"unsupported kind '{specs['kind']}'")
        f = getattr(np, specs['kind'])
        only_param = {key:value for key, value in specs.items() if key != 'kind'}
        try:
            parameter_np = f(**only_param)  
        except TypeError as e:
            raise TypeError(f'in config file:{config_path} some parameter variables ({only_param}) are not right.') from e
        return parameter_np.tolist()
    else:
        return specs
                    
def _create_parameter_lists(config, config_path):
    for run in config.get("runs", [config]):
        for i in run.values():
            for n in i.values():
                for param, specs in n.items():
                    param_list = _expand_specs(specs, config_path)
                    n[param] = param_list   

    return config

def _calc_total_combinations(config):
    all_total_comb_list = []
    for run in config.get("runs", [config]):
        total_comb = 1
        for method in run.values():
            method_count = 0
            for algo in method.values():    
                algo_len_list = []
                for param_list in algo.values():
                    if isinstance(param_list, list):
                        algo_len_list.append(len(param_list))
                method_count += math.prod(algo_len_list)
            total_comb *= method_count
        all_total_comb_list.append(total_comb)
    return  all_total_comb_list

def _calc_reducer_combinations(config):
    all_reducer_comb_list = []
    for run in config.get("runs", [config]):
        method_comb = 0
        for algo in run.get('reducers').values():   
            algo_len_list = []
            for param_list in algo.values():
                if isinstance(param_list, list):
                    algo_len_list.append(len(param_list))
            method_comb += math.prod(algo_len_list)
        all_reducer_comb_list.append(method_comb)
    return  all_reducer_comb_list

def _expand_grid(param_dict):
    if not param_dict:
        yield {}
        return
    items = [(k, v if isinstance(v, (list, tuple)) else [v])
             for k, v in param_dict.items()]
    keys, values = zip(*items)
    for combo in product(*values):
        yield dict(zip(keys, combo))  

def _make_id(payload: dict):
    s = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()

def _build_tasks(config):

    for run in config.get("runs", []):
        reducers = run["reducers"]
        clusterers = run["clusterers"]
        for reducer, reducer_params in reducers.items():
            for reducer_param in _expand_grid(reducer_params):
                reducer_id = _make_id(reducer_param)
                cluster_jobs = []
                for clusterer, cluster_params in clusterers.items():
                    for clusterer_param in _expand_grid(cluster_params):
                        clusterer_id = _make_id(clusterer_param)
                        job_dict = {"reducer_id": reducer_id, "clusterer_id":clusterer_id}
                        job_id = _make_id(job_dict)
                        cluster_jobs.append({
                            "clusterer_id": clusterer_id,
                            "clusterer": clusterer,
                            "clusterer_param": clusterer_param,
                            "job_id": job_id
                                             })
                yield {"reducer_id": reducer_id,
                       "reducer": reducer,
                       "reducer_param": reducer_param,
                       "clusterers": cluster_jobs}

def _init_worker(ids_path, emb_path, survival_path): 
    global CLINICAL_DF, TUMOR_ID, HIGH_D_EMB
    
    
    ids = np.load(ids_path, allow_pickle=False)
    if ids.ndim != 1:
        raise ValueError(f"tumor ids must be 1-D, got shape {ids.shape}")
    if ids.size == 0:
        raise ValueError("tumor id array is empty")
    ids = ids.astype(str)
    if (np.char.strip(ids) == "").any():
        raise ValueError("tumor ids contain empty values")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("tumor ids contain duplicates")
    TUMOR_ID = pd.DataFrame({"tumor_id": ids})
    
    emb = np.load(emb_path, allow_pickle=False)
    if emb.ndim != 2:
        raise ValueError(f"embeddings must be 2-D (n_samples, n_features), got shape {emb.shape}")
    if not np.issubdtype(emb.dtype, np.number):
        raise ValueError(f"embeddings are not numeric (dtype {emb.dtype})")
    if emb.shape[0] != len(ids):
        raise ValueError(
            f"row mismatch: {emb.shape[0]} embeddings but {len(ids)} tumor ids"
        )
    HIGH_D_EMB = emb.astype(float)
    if not np.isfinite(HIGH_D_EMB).all():
        raise ValueError("embeddings contain NaN or infinite values")
    
    CLINICAL_DF = pd.read_csv(survival_path, sep="\t", comment='#') 
    if CLINICAL_DF.empty:
        raise ValueError('clinical dataframe contains no row')
    required = ["PATIENT_ID", "OS_STATUS", "OS_MONTHS"]
    missing = [c for c in required if c not in CLINICAL_DF.columns]
    if missing:
        raise ValueError(f"Missing columns in clinical file: {missing}")
    if CLINICAL_DF['PATIENT_ID'].duplicated().any():
        raise ValueError('patient id contains duplicate ids')
    if CLINICAL_DF["PATIENT_ID"].isna().any():
        raise ValueError("patient id contains missing values")

def _append_rows(csv_path: Path, rows: list[dict], first_cols: list[str] = None):
    if not rows:
        return
    df = pd.DataFrame(rows)
        
    if first_cols:
        cols = first_cols + [c for c in df.columns if c not in first_cols]
        df = df[cols]

    write_header = not csv_path.exists()
    df.to_csv(csv_path, mode="a", index=False, header=write_header)

def _save_results_to_csv(output_dir, results, file_name, index=False, header=False):

    if isinstance(results, np.ndarray):
        results_df = pd.DataFrame(results)
        output_path = Path(output_dir) / file_name
        results_df.to_csv(output_path, index=index, header=header)
    else:
        results_df = results
        output_path = Path(output_dir) / file_name
        results_df.to_csv(output_path, index=index, header=header)

def _reducer_pipeline(reducer_id, reducer_type, reducer_params, low_d_emb_dir,  high_d_embedding, max_attempts = 100):
    
    low_d_emb_path = reducer_id + ".csv"
    p = low_d_emb_dir.joinpath(low_d_emb_path)

    if p.exists():
        low_d_emb = np.loadtxt(p, delimiter=',')
    else:
        if reducer_type == "umap":
            umap_red = umap.UMAP(**reducer_params).fit(high_d_embedding)
            low_d_emb = umap_red.embedding_

        elif reducer_type == "tsne":
            best_kl = float("inf")
            best_estimator = None
            attempts = 0
            i = 0

            while i < 2 and attempts < max_attempts:
                t_sne = TSNE(**reducer_params).fit(high_d_embedding)
                attempts += 1
                kl_div = t_sne.kl_divergence_
                if np.isfinite(kl_div):
                    if kl_div < best_kl:
                        best_kl = kl_div
                        best_estimator = t_sne
                        i = 0
                    else:
                        i += 1
            
            if best_estimator:
                low_d_emb = best_estimator.embedding_
            else:
                raise RuntimeError('no finite kl divergence returned by tsne estimator')
                    
                
        elif reducer_type == "pca":
            pca = PCA(**reducer_params)
            low_d_emb = pca.fit_transform(high_d_embedding)
        
        else:
            raise ValueError('unknown clustering algorith detected')
        
        _save_results_to_csv(low_d_emb_dir, low_d_emb, low_d_emb_path)
    
    return low_d_emb

def _assign_soft_cluster_labels(membership_vectors):

    soft_labels = np.empty((membership_vectors.shape[0]), dtype=int)
    probabilities = np.empty((membership_vectors.shape[0]), dtype=float)
    for i in range(membership_vectors.shape[0]):
        
        if np.any(membership_vectors[i]):
            soft_label = np.argmax(membership_vectors[i])
            prob = membership_vectors[i][soft_label]
        else:
            soft_label = -1
            prob = 0.0

        soft_labels[i] = soft_label

        probabilities[i] = prob
    
    return soft_labels, probabilities
            
def _hdbscan_cluster(emb, **kwargs):

    clusterer = hdbscan.HDBSCAN(**kwargs)
    clusterer.fit(emb)

    hard_labels = clusterer.labels_

    if kwargs.get('prediction_data', False):
        membership_vectors = hdbscan.prediction.all_points_membership_vectors(clusterer)
    else:
        membership_vectors = None

    return membership_vectors, hard_labels

def _optics_cluster(emb, **kwargs):

    clusterer = OPTICS(**kwargs).fit(emb)
    labels = clusterer.labels_
    reachability = clusterer.reachability_
    
    return labels, reachability

def _affinity_propagation_cluster(emb, **kwargs):

    clusterer = AffinityPropagation(**kwargs).fit(emb)
    labels = clusterer.labels_
    n_iter = clusterer.n_iter_

    return labels, n_iter

def _build_cluster_results_df(ids, **kwargs):

    results = pd.concat([ids, pd.DataFrame(kwargs)], axis=1)
    return results

def _cluster_pipeline(low_d_emb, cluster_type, cluster_params, tumor_ids, job_id):

    if cluster_type == "hdbscan":
        membership_vectors, hard_labels = _hdbscan_cluster(low_d_emb, **cluster_params)

        if membership_vectors is not None:
            labels, probabilities = _assign_soft_cluster_labels(membership_vectors)
        else:
            labels = hard_labels
        
        if membership_vectors is not None:
            cluster_results = _build_cluster_results_df(tumor_ids, hard_labels=hard_labels, labels=labels, probabilities=probabilities)
    
        else:
            cluster_results = _build_cluster_results_df(tumor_ids, labels=labels)
        
    elif cluster_type == "optics":
        labels, reachability = _optics_cluster(low_d_emb, **cluster_params)

        cluster_results = _build_cluster_results_df(tumor_ids, reachability=reachability, labels=labels)
            
    elif cluster_type == "affinity_propagation":
        labels, n_iter = _affinity_propagation_cluster(low_d_emb, **cluster_params)
        
        cluster_results = _build_cluster_results_df(tumor_ids, labels=labels)
    else:
        raise ValueError('unknown clustering algorithm detected')

    return cluster_results, job_id

def _n_clusters_excluding_noise(results):

    unique_labels = set(results['labels'].tolist())
    cluster_labels = [x for x in unique_labels if x != -1]
    return len(cluster_labels)

def _calc_noise_ratio(results):

    mask = results['labels'] == -1

    return mask.mean()
        
def _test_clustering(clustering_results, min_n_cluster , max_n_cluster, time_col, status_col, clinical_id_col, patient_id_col, labels_col, min_n_per_cluster, p_adjust_method, alpha, verbose):

    cluster_number = _n_clusters_excluding_noise(clustering_results)
    if cluster_number < min_n_cluster or cluster_number > max_n_cluster:
        raise SkipClusterParams()

    noise_ratio = _calc_noise_ratio(clustering_results)
    if noise_ratio >= 0.2:
        raise SkipClusterParams()

def _subsample_emb(emb, random_state, perturbation_percent):

    rng = np.random.default_rng(random_state)
    n = emb.shape[0]

    n_remove = int(np.floor(perturbation_percent * n))
    removed_emb_idx = rng.choice(n, size=n_remove, replace=False)

    mask = np.ones(n, dtype=bool)
    mask[removed_emb_idx] = False

    remaining_emb = emb[mask]
    return removed_emb_idx, remaining_emb

def _subsample_n_cluster(emb, cluster_type, cluster_params, job_id ,results, iter_num, perturbation_percent):

    removed_emb_idx, remaining_emb = _subsample_emb(emb, iter_num, perturbation_percent)
    remaining_ids = TUMOR_ID.drop(index=removed_emb_idx).reset_index(drop=True)
    subsample_results, job_id = _cluster_pipeline(remaining_emb, cluster_type, cluster_params, tumor_ids=remaining_ids, job_id=job_id) 
    
    remaining_results = results.drop(index=removed_emb_idx)

    return subsample_results, remaining_results

def _cluster_robustness_test_pipeline(job_id, cluster_type, cluster_params, emb, results, perturbation_iteration, perturbation_percent):

    def _summary(values, prefix):

        arr = np.asarray(values, dtype=float)

        return {
            f"{prefix}_median" : float(np.median(arr)),
            f"{prefix}_std" : float(np.std(arr, ddof=1)),
        }

    ari_scores = []
    ami_scores = []
    fm_scores = []
    failed_perturbations = 0

    for i in range(perturbation_iteration):
        try:
            perturbed_results, remaining_original_results = _subsample_n_cluster(emb, cluster_type, cluster_params, job_id, results, i, perturbation_percent)

            remaining_original_labels = remaining_original_results["labels"].to_numpy()

            perturbed_labels = perturbed_results["labels"].to_numpy()
            
            ari_score = adjusted_rand_score(remaining_original_labels, perturbed_labels)
            ami_score = adjusted_mutual_info_score(remaining_original_labels, perturbed_labels)
            fm_score = fowlkes_mallows_score(remaining_original_labels, perturbed_labels)

        except SkipClusterParams:
            ari_score = -1.0
            ami_score = -1.0
            fm_score = 0.0
            failed_perturbations += 1
        
        ari_scores.append(ari_score)
        ami_scores.append(ami_score)
        fm_scores.append(fm_score)
        
    labels = results["labels"].to_numpy()

    orig_silh_score = silhouette_score(HIGH_D_EMB, labels)
    red_silh_score = silhouette_score(emb, labels)
    orig_ch_score = calinski_harabasz_score(HIGH_D_EMB, labels)
    red_ch_score = calinski_harabasz_score(emb, labels)
    orig_db_score = davies_bouldin_score(HIGH_D_EMB, labels)
    red_db_score = davies_bouldin_score(emb, labels)    

    cvi = {
        "n_perturbation_iterations": perturbation_iteration,
        "n_failed_perturbations": failed_perturbations,
        "failed_perturbation_fraction": failed_perturbations / perturbation_iteration,

        "orig_silh": orig_silh_score,
        "red_silh": red_silh_score,

        "orig_ch": orig_ch_score, 
        "red_ch_score": red_ch_score, 
        
        "orig_db_score": orig_db_score, 
        "red_db_score": red_db_score,

        **_summary(ari_scores, "ari"),
        **_summary(ami_scores, "ami"),
        **_summary(fm_scores, "fm_score")
        }

    gc.collect()

    return cvi

def _worker(task, survival_dir, cluster_dir, low_d_emb_dir, min_n_cluster, max_n_cluster,  perturbation_percent, perturbation_iteration, time_col, status_col, clinical_id_col, patient_id_col, labels_col, min_n_per_cluster, p_adjust_method,alpha, keep_all_results, verbose):

    reducer_id = task['reducer_id']
    reducer_type = task["reducer"]
    reducer_param = task["reducer_param"]
    if verbose:
        print("Starting reducer:", reducer_type, reducer_param, flush=True)
    cluster_jobs = task["clusterers"]

    rows = []

    low_d_emb = _reducer_pipeline(reducer_id=reducer_id ,reducer_type=reducer_type, reducer_params=reducer_param, low_d_emb_dir=low_d_emb_dir, high_d_embedding=HIGH_D_EMB)

    for job in cluster_jobs:
        job_id = job["job_id"]
        cluster_type = job["clusterer"]
        cluster_params = job["clusterer_param"]
        try:
            clustering_results, job_id = _cluster_pipeline(low_d_emb, cluster_type, cluster_params, TUMOR_ID, job_id) 
            try:
                _test_clustering(clustering_results=clustering_results, min_n_cluster= min_n_cluster, max_n_cluster=max_n_cluster, time_col=time_col, status_col=status_col, clinical_id_col=clinical_id_col, patient_id_col=patient_id_col, labels_col=labels_col, min_n_per_cluster=min_n_per_cluster, p_adjust_method=p_adjust_method, alpha=alpha, verbose=verbose)
            except SkipClusterParams:
                if keep_all_results:
                    # _save_results_to_csv(survival_dir, survival_results, f"{job_id}.csv", header=True)
                    _save_results_to_csv(cluster_dir, clustering_results, f"{job_id}.csv", header=True)
                continue  # skip robustness test + cvi row, filters weren't passed
            
            # _save_results_to_csv(survival_dir, survival_results, f"{job_id}.csv", header=True)
            _save_results_to_csv(cluster_dir, clustering_results, f"{job_id}.csv", header=True)
            
            cvi = _cluster_robustness_test_pipeline(job_id, cluster_type, cluster_params, low_d_emb, clustering_results, perturbation_iteration, perturbation_percent)
           
            cvi['job_id'] = job_id
            # cvi["significant_count"] = significant_count
            # cvi["top_pair_count"] = top_pair_count
            rows.append(cvi)
            # print('row appended', flush=True)
        except SkipClusterParams:
            continue
        except Exception as e:
            raise e
        finally:
            plt.close("all")
    # print("Finished reducer:", reducer_type, reducer_params, "rows:", len(rows), flush=True)
    return rows
    
def _run_parallel(
                 config_path: Path,
                 survival_dir: Path, 
                 cluster_dir: Path,
                 low_d_emb_dir: Path,
                 csv_path: Path, 
                 ids_path:Path,
                 emb_path:Path,
                 survival_path: Path,
                 emb_manifest_path: Path,
                 cluster_manifest_path: Path,
                 job_manifest_path: Path,
                 min_n_cluster: int, 
                 max_n_cluster: int, 
                 perturbation_percent: float,
                 perturbation_iteration: int,
                 time_col, 
                 status_col,
                 clinical_id_col,
                 patient_id_col, 
                 labels_col, 
                 min_n_per_cluster, 
                 p_adjust_method,
                 alpha: float,
                 keep_all_results: bool, 
                 verbose: bool,
                 max_workers: int = 8, 
                 chunk_flush: int = 300,
                 max_tasks_per_child: int = 1,
                 ):

    buffer: list[dict] = []
    def _unlink_path(path):
        if path.exists():
            path.unlink()

    _unlink_path(csv_path)
    _unlink_path(emb_manifest_path)
    _unlink_path(cluster_manifest_path)
    _unlink_path(job_manifest_path)
    
    for cluster_file in cluster_dir.glob('*.csv'):
        cluster_file.unlink()

    with open(config_path) as fh:
        config = json.load(fh)

    config = _create_parameter_lists(config, config_path)

    total_comb_list = _calc_total_combinations(config)

    reducer_comb_list = _calc_reducer_combinations(config)

    task_iter = _build_tasks(config)

    futures = set()
            
    def _submit_next(executor):
        try:
            task = next(task_iter)

            emb_manifest_keys = ['reducer_id', 'reducer', 'reducer_param']
            emb_manifest = [{k: task[k] for k in emb_manifest_keys}]
            _append_rows(emb_manifest_path, emb_manifest, ['reducer_id'])

            cluster_manifest_keys = ['clusterer_id','clusterer','clusterer_param']
            cluster_manifest = [{c: cluster_dict[c] for c in cluster_manifest_keys} for cluster_dict in task["clusterers"]]
            _append_rows(cluster_manifest_path, cluster_manifest, ['clusterer_id'])

            job_manifest_keys = ['clusterer_id','job_id']
            job_manifest = []
            for job_dict in task["clusterers"]:
                job = {}
                job = {'reducer_id': task['reducer_id']}
                for key in job_manifest_keys:
                    job[key] = job_dict[key]
                job_manifest.append(job)
            _append_rows(job_manifest_path, job_manifest, ['job_id','reducer_id','clusterer_id'])
        except StopIteration:
            return False
        
        futures.add(executor.submit(_worker, task, survival_dir, cluster_dir, low_d_emb_dir, min_n_cluster, max_n_cluster, perturbation_percent,perturbation_iteration, time_col, status_col, clinical_id_col, patient_id_col, labels_col, min_n_per_cluster, p_adjust_method,alpha,keep_all_results, verbose))
        return True

    finished_reducers = 0

    percentage = (finished_reducers/reducer_comb_list[0])*100

    print(f"\r{percentage:.2f}% of {total_comb_list[0]} is done ", end="", flush=True)
    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_worker,
        initargs=(ids_path, emb_path, survival_path),
        max_tasks_per_child=max_tasks_per_child,
    ) as ex:
  
        for _ in range(max_workers):
            if not _submit_next(ex):
                break

        while futures:
            done, futures = wait(futures, return_when=FIRST_COMPLETED)

            for fut in done:
                try:
                    rows = fut.result()
                    finished_reducers += 1
                    percentage = (finished_reducers/reducer_comb_list[0])*100
                    print(f"\r{percentage:.2f}% of {total_comb_list[0]} is done ", end="", flush=True)
                except Exception as e:
                    print("WORKER CRASHED:", repr(e), e, flush=True)
                    raise e

                _submit_next(ex)

                if not rows:
                    continue

                buffer.extend(rows) 

                if len(buffer) >= chunk_flush:
                    _append_rows(csv_path, buffer, ['job_id'])
                    buffer.clear()

    # final flush
    _append_rows(csv_path, buffer, ['job_id'])

    buffer.clear()
    gc.collect()

def main():
    args = _parse_args()

    ids_path=args.ids_path
    emb_path=args.emb_path
    config_path = args.config
    survival_path = args.survival_data
    min_n_cluster = args.min_n_cluster
    max_n_cluster = args.max_n_cluster
    alpha = args.alpha
    max_workers = args.max_workers
    max_tasks_per_child = args.max_tasks_per_child
    perturbation_percent = args.perturbation_percent
    perturbation_iteration = args.perturbation_iteration
    verbose = args.verbose
    time_col = args.time_col
    status_col = args.status_col
    clinical_id_col = args.clinical_id_col
    patient_id_col = args.patient_id_col
    labels_col = args.labels_col
    min_n_per_cluster = args.min_n_per_cluster
    p_adjust_method = args.p_adjust_method
    chunk_flush = args.chunk_flush
    keep_all_results = args.keep_all_results
    
    
    output_dir, low_d_emb_dir, plot_dir, cluster_dir, survival_dir = _prepare_output_dirs(args.output_dir)

    cvi_path = output_dir / "cvi.csv"
    emb_manifest_path = low_d_emb_dir / 'manifest.csv'
    cluster_manifest_path = cluster_dir / 'manifest.csv'
    job_manifest_path = output_dir / "job_manifest.csv"

    _run_parallel(config_path,survival_dir, cluster_dir, low_d_emb_dir,  cvi_path,ids_path, emb_path, survival_path, emb_manifest_path, cluster_manifest_path, job_manifest_path, min_n_cluster, max_n_cluster, perturbation_percent, perturbation_iteration, time_col, status_col, clinical_id_col, patient_id_col, labels_col, min_n_per_cluster, p_adjust_method, alpha,keep_all_results, verbose,  max_workers=max_workers, chunk_flush=chunk_flush, max_tasks_per_child =max_tasks_per_child)
        
if __name__ == "__main__":
    plt.ioff()  
    try:
        main()
    finally:
        plt.close("all")   