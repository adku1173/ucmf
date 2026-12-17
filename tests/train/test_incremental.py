"""Tests for ucmf.train incremental training; skipped without the ``train`` extra."""

import pytest

pytest.importorskip('ray')

from ucmf.optim import diagonal_scale  # noqa: E402
from ucmf.scaling import normalize_operator  # noqa: E402
from ucmf.train import TrainingResult, incremental, train_model  # noqa: E402
from ucmf.train.utils import build_model, build_operator, iterate_batches, prepare_data  # noqa: E402

from configs import training_config  # noqa: E402

import torch  # noqa: E402

M, N_DIM, N_SAMPLES = 6, 10, 16
STAGES, STEPS = 2, 3
MODEL_KWARGS = {'num_iterations': 3, 'gamma_init': 0.3, 'theta_init': 0.01, 'num_measurements': M}


@pytest.fixture
def problem():
    torch.manual_seed(0)
    A = torch.randn(M, N_DIM, dtype=torch.float64)
    q = torch.rand(N_SAMPLES, N_DIM, dtype=torch.float64).clamp_min(0)
    return A, q @ A.T, q


def make_config(A, **overrides):
    settings = {'operator_name': 'MatrixMult', 'operator_kwargs': {'matrix': A}, 'model_kwargs': MODEL_KWARGS}
    return training_config(
        **{**settings, 'stages': STAGES, 'steps_per_stage': STEPS, 'learning_rate': 1e-2, **overrides}
    )


def run(problem, **overrides):
    A, y, q = problem
    return train_model(make_config(A, **overrides), y_train=y, y_val=y[:4], q_train=q, q_val=q[:4])


def test_history_matches_reported_metrics(problem):
    result = run(problem)
    assert isinstance(result, TrainingResult)
    assert [entry['step'] for entry in result.history] == list(range(1, STAGES * STEPS + 1))
    losses = {'train_loss', 'val_loss', 'stage_best_val_loss', 'val_nmse'}
    timing = {'train_seconds', 'val_seconds'}
    assert set(result.history[0]) == {'stage', 'step', 'rejected_steps'} | timing | losses
    assert set(result.state_dict) == {'B', '_gamma', '_theta'}


def test_validation_points_time_training_and_validation(problem):
    for entry in run(problem).history:
        assert 0 < entry['train_seconds'] < 60 and 0 < entry['val_seconds'] < 60


def test_best_val_loss_belongs_to_last_stage(problem):
    result = run(problem)
    last_stage = [entry['val_loss'] for entry in result.history if entry['stage'] == STAGES]
    assert result.best_val_loss == min(last_stage) == result.history[-1]['stage_best_val_loss']


class _NanGradient(torch.autograd.Function):
    """Identity in the forward pass, NaN gradient in the backward pass."""

    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        return torch.full_like(grad, float('nan'))


@pytest.mark.parametrize('fault', ['loss', 'gradient'])
def test_nonfinite_step_is_rejected_and_restores_the_stage_best(problem, monkeypatch, fault):
    """Training step 2 turns non-finite; it is rejected instead of corrupting the parameters."""
    build_loss = incremental.build_loss
    calls = []

    def faulty_build_loss(config):
        objective = build_loss(config)

        def faulty(*args):
            loss = objective(*args)
            if torch.is_grad_enabled():  # training steps only, not the validation
                calls.append(None)
                if len(calls) == 2:
                    return loss * float('nan') if fault == 'loss' else _NanGradient.apply(loss)
            return loss

        return faulty

    monkeypatch.setattr(incremental, 'build_loss', faulty_build_loss)
    result = run(problem)
    assert [entry['rejected_steps'] for entry in result.history] == [0, 1, 0, 0, 0, 0]
    # the rejected step leaves the best state of step 1, so its validation repeats step 1
    assert result.history[1]['val_loss'] == result.history[0]['val_loss']
    assert all(torch.isfinite(torch.tensor(entry['val_loss'])) for entry in result.history)
    assert all(torch.isfinite(value).all() for value in result.state_dict.values())


def test_new_layer_starts_from_its_predecessor(problem, monkeypatch):
    """Every step of stage 2 is rejected, so layer 2 keeps its warm start from layer 1."""
    build_loss = incremental.build_loss

    def faulty_build_loss(config):
        objective = build_loss(config)

        def faulty(solve, y, q, t, *args):
            loss = objective(solve, y, q, t, *args)
            return loss * float('nan') if torch.is_grad_enabled() and t == 2 else loss

        return faulty

    monkeypatch.setattr(incremental, 'build_loss', faulty_build_loss)
    result = run(problem)
    assert [entry['rejected_steps'] for entry in result.history] == [0, 0, 0, 1, 1, 1]
    initial = build_model(make_config(problem[0])).state_dict()
    for key in ('_gamma', '_theta'):
        trained = result.state_dict[key]
        assert trained[0] != initial[key][0]  # layer 1 was trained in stage 1
        assert trained[1] == trained[0]  # layer 2 starts from layer 1
    assert result.state_dict['_theta'][2] == initial['_theta'][2]  # later layers: rescaling changes only gamma


@pytest.mark.parametrize('gram_rescaling', [True, False])
def test_gram_rescaling_sets_gram_scale_one(problem, gram_rescaling):
    settings = {'learning_rate': 0.5, 'gram_rescaling': gram_rescaling}  # large rate: the weight scale drifts
    config = make_config(problem[0], **settings)
    model = build_model(config)
    model.load_state_dict(run(problem, **settings).state_dict)
    operator, _ = normalize_operator(build_operator(config))
    with torch.no_grad():
        scale = diagonal_scale(model.gram_diagonal(operator))
    assert torch.isclose(scale, torch.tensor(1.0, dtype=torch.float64)) == gram_rescaling


def test_batches_are_full_and_without_replacement_per_epoch():
    config = make_config(torch.eye(M, dtype=torch.float64), batch_size=5)
    batches = iterate_batches(config, N_SAMPLES)
    epoch = [next(batches)[0] for _ in range(3)]  # 16 // 5 full batches, one index dropped
    assert all(batch.shape == (5,) for batch in epoch)
    assert len(set(torch.cat(epoch).tolist())) == 15


def test_too_few_samples_for_one_batch_rejected(problem):
    with pytest.raises(ValueError, match='fewer than batch_size=32'):
        run(problem, batch_size=32)


def test_compiled_training_matches_eager(problem):
    torch._dynamo.reset()  # fresh compile cache: the recompile limit would silently fall back to eager
    compiled, eager = run(problem, compile=True).history, run(problem).history
    for entry, expected in zip(compiled, eager, strict=True):
        assert entry['train_loss'] == pytest.approx(expected['train_loss'], rel=1e-9)
        assert entry['val_loss'] == pytest.approx(expected['val_loss'], rel=1e-9)


def test_training_is_invariant_to_a_global_scale_of_A(problem):
    """``s A`` with targets ``q / s`` normalizes to the same problem."""
    A, y, q = problem
    scaled = train_model(make_config(3.0 * A), y_train=y, y_val=y[:4], q_train=q / 3.0, q_val=q[:4] / 3.0)
    for entry, expected in zip(scaled.history, run(problem).history, strict=True):
        assert entry['train_loss'] == pytest.approx(expected['train_loss'])


def test_equireg_is_invariant_to_per_sample_data_scaling(problem):
    """Equiregularization removes the per-sample scales before the solver sees the data."""
    A, y, q = problem
    c = torch.rand(N_SAMPLES, 1, dtype=torch.float64) * 10 + 0.1
    config = make_config(A)
    scaled = train_model(config, y_train=c * y, y_val=c[:4] * y[:4], q_train=c * q, q_val=c[:4] * q[:4])
    reference = run(problem)
    for entry, expected in zip(scaled.history, reference.history, strict=True):
        assert entry['train_loss'] == pytest.approx(expected['train_loss'])


def test_equireg_requires_nonnegative_model(problem):
    A, _, _ = problem
    model_kwargs = {**MODEL_KWARGS, 'nonnegative': False}
    with pytest.raises(ValueError, match='requires a nonnegative model'):
        make_config(A, model_kwargs=model_kwargs)
    make_config(A, model_kwargs=model_kwargs, data_scaling='none')


def test_weighted_iterates_change_the_loss(problem):
    # Stage 1 has one iterate, so both runs agree until the first step of stage 2.
    weighted, final = run(problem, w=0.5).history[STEPS], run(problem).history[STEPS]
    assert weighted['train_loss'] > final['train_loss']  # the earlier iterate adds a positive term


def test_val_nmse_is_recorded_for_any_loss_exactly_with_q_val(problem):
    A, y, q = problem
    config = make_config(A, loss='lasso', loss_kwargs={'lam': 0.1})
    with_q = train_model(config, y_train=y, y_val=y[:4], q_val=q[:4]).history
    without_q = train_model(config, y_train=y, y_val=y[:4]).history
    assert all('val_nmse' in entry for entry in with_q)
    assert not any('val_nmse' in entry for entry in without_q)


def test_val_nmse_equals_val_loss_for_unweighted_nmse(problem):
    for entry in run(problem).history:
        assert entry['val_nmse'] == pytest.approx(entry['val_loss'])


def test_supervised_loss_requires_targets(problem):
    A, y, _ = problem
    with pytest.raises(ValueError, match='requires source-strength targets'):
        train_model(make_config(A), y_train=y, y_val=y[:4])


def test_invalid_config_rejected(problem):
    A, _, _ = problem
    for overrides, match in [
        ({'model_name': 'Nope'}, 'model_name'),
        ({'model_name': 'FISTA'}, 'model_name'),
        ({'operator_name': 'Nope'}, 'operator_name'),
        ({'loss': 'nope'}, 'loss'),
        ({'w': 1.5}, 'w must lie'),
        ({'data_scaling': 'nope'}, 'data_scaling'),
        ({'stages': 0}, 'stages'),
        ({'batch_size': 0}, 'batch_size'),
        ({'precision': 'float16'}, 'precision'),
    ]:
        with pytest.raises(ValueError, match=match):
            make_config(A, **overrides)


def test_operator_must_match_config_precision(problem):
    with pytest.raises(ValueError, match='operator must have dtype'):
        run(problem, precision='float32')


def test_model_initialization_is_seeded_without_touching_the_global_rng(problem):
    model_kwargs = {'gamma_init': 0.3, 'theta_init': 0.01, 'lstm_dim': 5, 'num_measurements': M}
    configs = [make_config(problem[0], model_name='NA_AdaLFISTASW', model_kwargs=model_kwargs, seed=s) for s in (0, 1)]
    global_state = torch.random.get_rng_state()
    first, second, other = (build_model(config).state_dict() for config in (configs[0], configs[0], configs[1]))
    assert torch.equal(torch.random.get_rng_state(), global_state)
    torch.testing.assert_close(first, second, rtol=0, atol=0, equal_nan=True)  # normalizers: NaN until init
    assert not torch.equal(first['controller.lstm.weight_ih'], other['controller.lstm.weight_ih'])


def test_na_model_initializes_normalizers(problem):
    model_kwargs = {'gamma_init': 0.3, 'theta_init': 0.01, 'lstm_dim': 5, 'num_measurements': M}
    result = run(problem, model_name='NA_AdaLFISTASW', model_kwargs=model_kwargs)
    assert len(result.history) == STAGES * STEPS


NA_KWARGS = {'gamma_init': 0.3, 'theta_init': 0.01, 'lstm_dim': 5, 'num_measurements': M}


def initial_feature_statistics(config, y, q, samples):
    """Mean and population std of the closed-form start features ``(||y||_1 / m, ||D^T y||_1)``."""
    operator, _ = normalize_operator(build_operator(config))
    y = prepare_data(config, operator, y, q)[0][samples]
    features = torch.stack((y.abs().sum(1) / y.shape[1], operator.adjoint(y).abs().sum(1)), dim=1)
    return features.mean(0), features.std(0, unbiased=False)


@pytest.mark.parametrize('subset', [False, True], ids=['all-samples', 'random-subset'])
def test_na_feature_statistics_come_from_random_training_samples(problem, monkeypatch, subset):
    """Identity weights at the zero start; with N <= NORMALIZER_SAMPLES, the full training set."""
    A, y, q = problem
    config = make_config(A, model_name='NA_AdaLFISTASW', model_kwargs=NA_KWARGS)
    if subset:
        monkeypatch.setattr(incremental, 'NORMALIZER_SAMPLES', 5)
        samples = torch.randperm(N_SAMPLES, generator=torch.Generator().manual_seed(config.seed))[:5]
    else:
        samples = torch.arange(N_SAMPLES)
    state = train_model(config, y_train=y, y_val=y[:4], q_train=q, q_val=q[:4]).state_dict
    mean, std = initial_feature_statistics(config, y, q, samples)
    torch.testing.assert_close(state['controller.feature_mean'], mean)
    torch.testing.assert_close(state['controller.feature_std'], std)


def test_na_feature_statistics_leave_batches_and_global_rng_unchanged(problem, monkeypatch):
    A, y, q = problem
    config = make_config(A, model_name='NA_AdaLFISTASW', model_kwargs=NA_KWARGS)
    drawn = []

    def recording_batches(*args):
        for batch in iterate_batches(*args):
            drawn.append(batch[0])
            yield batch

    monkeypatch.setattr(incremental, 'iterate_batches', recording_batches)
    global_state = torch.random.get_rng_state()
    train_model(config, y_train=y, y_val=y[:4], q_train=q, q_val=q[:4])
    assert torch.equal(torch.random.get_rng_state(), global_state)
    expected = iterate_batches(config, N_SAMPLES)
    assert len(drawn) == STAGES * STEPS
    for samples in drawn:
        torch.testing.assert_close(samples, next(expected)[0])
