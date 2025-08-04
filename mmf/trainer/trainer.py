""" this is the trainer for the flow matching model """

import copy
from math import ceil
import numpy as np
import os
import time
import torch
from collections import defaultdict
from tqdm.autonotebook import tqdm

# Add wandb import
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available. Install with: pip install wandb")

from torch_robotics.torch_utils.torch_timer import TimerCUDA
from torch_robotics.torch_utils.torch_utils import dict_to_device, DEFAULT_TENSOR_ARGS, to_numpy


def get_num_epochs(num_train_steps, batch_size, dataset_len):
    return ceil(num_train_steps * batch_size / dataset_len)


def save_models_to_disk(models_prefix_l, epoch, total_steps, checkpoints_dir=None):
    """Save multiple models with prefixes"""
    for model, prefix in models_prefix_l:
        if model is not None:
            save_model_to_disk(model, epoch, total_steps, checkpoints_dir, prefix=f'{prefix}_')


def save_model_to_disk(model, epoch, total_steps, checkpoints_dir=None, prefix='model_'):
    """Save individual model to disk"""
    if hasattr(model, 'is_frozen') and model.is_frozen:
        return

    # Save state dict (this should work without issues)
    torch.save(model.state_dict(), os.path.join(checkpoints_dir, f'{prefix}current_state_dict.pth'))
    torch.save(model.state_dict(), os.path.join(checkpoints_dir, f'{prefix}epoch_{epoch:04d}_iter_{total_steps:06d}_state_dict.pth'))
    
    # For full model saving, temporarily remove wandb hooks to avoid pickling issues
    try:
        # Save full model (try to handle wandb hooks)
        torch.save(model, os.path.join(checkpoints_dir, f'{prefix}current.pth'))
        torch.save(model, os.path.join(checkpoints_dir, f'{prefix}epoch_{epoch:04d}_iter_{total_steps:06d}.pth'))
    except Exception as e:
        # If full model saving fails due to wandb hooks, just save state dict
        print(f"Warning: Full model saving failed ({e}), saved state dict instead.")
        print(f"Model state dict saved to: {prefix}current_state_dict.pth")


def save_losses_to_disk(train_losses, val_losses, checkpoints_dir=None):
    """Save training and validation losses"""
    np.save(os.path.join(checkpoints_dir, f'train_losses.npy'), train_losses)
    np.save(os.path.join(checkpoints_dir, f'val_losses.npy'), val_losses)


class EarlyStopper:
    """Early stopping utility"""
    def __init__(self, patience=10, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = torch.inf

    def early_stop(self, validation_loss):
        if self.patience == -1:
            return False
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


class EMA:
    """
    Exponential Moving Average for model parameters
    """
    def __init__(self, beta=0.995):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ema_model, current_model):
        """Update EMA model with current model parameters"""
        for ema_params, current_params in zip(ema_model.parameters(), current_model.parameters()):
            old_weight, up_weight = ema_params.data, current_params.data
            ema_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        """Update moving average"""
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new



def train(model=None, train_dataloader=None, epochs=None, lr=None, steps_til_summary=None, model_dir=None, loss_fn=None,
          train_subset=None,
          summary_fn=None, steps_til_checkpoint=None,
          val_dataloader=None, val_subset=None,
          clip_grad=False,
          clip_grad_max_norm=1.0,
          val_loss_fn=None,
          optimizers=None, steps_per_validation=100, max_steps=None,
          # NEW: EMA parameters matching MMD
          use_ema: bool = True,
          ema_decay: float = 0.995, 
          step_start_ema: int = 1000, 
          update_ema_every: int = 10,
          use_amp=False,
          early_stopper_patience=-1,
          debug=False,
          tensor_args=DEFAULT_TENSOR_ARGS,
          # WandB parameters
          wandb_mode: str = 'disabled',
          wandb_entity: str = None,
          wandb_project: str = 'mmf_training',
          wandb_group: str = None,
          # Scheduler parameters
          use_scheduler: bool = False,
          scheduler_T_max: int = 1000,
          scheduler_eta_min: float = 0.01,
          **kwargs
          ):

    print(f'\n------- TRAINING STARTED -------\n')
    
    # Initialize wandb if enabled
    if WANDB_AVAILABLE and wandb_mode in ['online', 'offline']:
        wandb.init(
            project=wandb_project,
            entity=wandb_entity,
            mode=wandb_mode,
            group=wandb_group,
            config={
                'lr': lr,
                'epochs': epochs,
                'max_steps': max_steps,
                'batch_size': train_dataloader.batch_size if train_dataloader else None,
                'use_ema': use_ema,
                'ema_decay': ema_decay,
                'step_start_ema': step_start_ema,
                'update_ema_every': update_ema_every,
                'use_amp': use_amp,
                'clip_grad': clip_grad,
                'clip_grad_max_norm': clip_grad_max_norm,
                'steps_til_summary': steps_til_summary,
                'steps_til_checkpoint': steps_til_checkpoint,
                'model_dir': model_dir,
                **kwargs
            }
        )
        print(f"📊 WandB logging enabled: {wandb_project}")
    else:
        print(f"📊 WandB logging disabled")
    
    print(f"Training Configuration:")
    ema_model = None
    if use_ema:
        # Exponential moving average model
        ema = EMA(beta=ema_decay)
        ema_model = copy.deepcopy(model)
        print(f"  EMA enabled: {use_ema}")
    
    # Model optimizers
    if optimizers is None:
        optimizers = [torch.optim.Adam(lr=lr, params=model.parameters())]
    # Learning rate scheduler
    scheduler = None
    if use_scheduler and optimizers:
        T_max = scheduler_T_max or (epochs * len(train_dataloader) if train_dataloader else 1000)
        eta_min = scheduler_eta_min or lr * 0.01
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizers[0], T_max=T_max, eta_min=eta_min
        )
        print(f"  📈 Cosine LR scheduler: T_max={T_max}, eta_min={eta_min}")
    else:
        print(f"  📈 No LR scheduler")

    # No sigma scheduling - keep sigma_min constant
    print(f"  🔧 Sigma_min: {model.sigma_min if hasattr(model, 'sigma_min') else 'N/A'} (constant)")


    # Automatic Mixed Precision
    #scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    scaler = torch.amp.GradScaler(device=tensor_args['device'], enabled=use_amp)

    if val_dataloader is not None:
        assert val_loss_fn is not None, "If validation set is passed, have to pass a validation loss_fn!"

    ## Build saving directories
    os.makedirs(model_dir, exist_ok=True)

    summaries_dir = os.path.join(model_dir, 'summaries')
    os.makedirs(summaries_dir, exist_ok=True)

    checkpoints_dir = os.path.join(model_dir, 'checkpoints')
    os.makedirs(checkpoints_dir, exist_ok=True)

    # Early stopping
    early_stopper = EarlyStopper(patience=early_stopper_patience, min_delta=0)

    stop_training = False
    train_steps_current = 0

    # save models before training
    save_models_to_disk([(model, 'model'), (ema_model, 'ema_model')], 0, 0, checkpoints_dir)

    # Watch model with wandb
    if WANDB_AVAILABLE and wandb.run is not None:
        wandb.watch(model, log='all', log_freq=steps_til_summary)

    with tqdm(total=len(train_dataloader) * epochs, mininterval=1 if debug else 60) as pbar:
        train_losses_l = []
        validation_losses_l = []
        for epoch in range(epochs):
            model.train()  # set model to training mode
            for step, train_batch_dict in enumerate(train_dataloader):
                ####################################################################################################
                # TRAINING LOSS
                ####################################################################################################
                with TimerCUDA() as t_training_loss:
                    train_batch_dict = dict_to_device(train_batch_dict, tensor_args['device'])

                    # Extract hard conditioning from the batch
                    # This is a critical step to ensure the model learns to respect start/goal constraints
                    hard_conds = {
                        0: train_batch_dict['traj_normalized'][:, 0, :],  # FIXED: use 'traj_normalized'
                        -1: train_batch_dict['traj_normalized'][:, -1, :]  # FIXED: use 'traj_normalized'
                    }

                    # Compute losses
                    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                        train_losses, train_losses_info = loss_fn(
                            model, 
                            train_batch_dict, 
                            train_subset.dataset, 
                            hard_conds=hard_conds  # Pass hard conditioning to the loss function
                        )

                    train_loss_batch = 0.
                    train_losses_log = {}
                    for loss_name, loss in train_losses.items():
                        single_loss = loss.mean()
                        train_loss_batch += single_loss
                        train_losses_log[loss_name] = to_numpy(single_loss).item()

                ####################################################################################################
                # SUMMARY
                if train_steps_current % steps_til_summary == 0:
                    # TRAINING
                    print(f"\n-----------------------------------------")
                    print(f"train_steps_current: {train_steps_current}")
                    print(f"Train loss: {train_loss_batch:.6f}")
                    print(f"t_training_loss: {t_training_loss.elapsed:.4f} sec")
                    if use_ema:
                        print(f"EMA status: {'Active' if train_steps_current >= step_start_ema else 'Warming up'}")
                    
                    # Log to wandb
                    if WANDB_AVAILABLE and wandb.run is not None:
                        wandb.log({
                            'train/loss': train_loss_batch.item(),
                            'train/step': train_steps_current,
                            'train/epoch': epoch,
                            "train/sigma_min": getattr(model, "sigma_min", 0.001),
                            'train/learning_rate': optimizers[0].param_groups[0]['lr'],
                            'train/time_per_step': t_training_loss.elapsed,
                            'train/ema_active': train_steps_current >= step_start_ema if use_ema else False,
                            **{f'train/{k}': v for k, v in train_losses_log.items()}
                        }, step=train_steps_current)

                ####################################################################################################
                # OPTIMIZE TRAIN LOSS BATCH
                with TimerCUDA() as t_training_optimization:
                    for optim in optimizers:
                        optim.zero_grad()

                    scaler.scale(train_loss_batch).backward()

                    if clip_grad:
                        for optim in optimizers:
                            scaler.unscale_(optim)
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            max_norm=clip_grad_max_norm if isinstance(clip_grad, bool) else clip_grad
                        )

                    for optim in optimizers:
                        scaler.step(optim)
                    
                    # Step the scheduler
                    if scheduler is not None:
                        scheduler.step()

                    # Step the sigma scheduler
                    # No sigma scheduling - keep sigma_min constant
                    # if sigma_scheduler is not None:
                    #     # Linear interpolation between start and end values
                    #     progress = min(train_steps_current / sigma_scheduler["total_steps"], 1.0)
                    #     current_sigma = sigma_scheduler["start_value"] * (1 - progress) + sigma_scheduler["end_value"] * progress
                    #     model.sigma_min = current_sigma

                    scaler.update()

                    # NEW: EMA update (matching MMD implementation)
                    if ema_model is not None and ema is not None:
                        if train_steps_current % update_ema_every == 0:
                            if train_steps_current < step_start_ema:
                                # Reset EMA parameters during warmup
                                ema_model.load_state_dict(model.state_dict())
                            else:
                                # Update EMA with current model
                                ema.update_model_average(ema_model, model)

                if train_steps_current % steps_til_summary == 0:
                    print(f"t_training_optimization: {t_training_optimization.elapsed:.4f} sec")

                ####################################################################################################
                # VALIDATION
                if val_dataloader is not None and train_steps_current % steps_per_validation == 0:
                    model.eval()
                    with torch.no_grad():
                        val_losses = []
                        for val_batch_dict in val_dataloader:
                            val_batch_dict = dict_to_device(val_batch_dict, tensor_args['device'])

                            # Extract hard conditioning from validation batch
                            hard_conds = {
                                0: val_batch_dict['traj_normalized'][:, 0, :],  # FIXED: use 'traj_normalized'
                                -1: val_batch_dict['traj_normalized'][:, -1, :]  # FIXED: use 'traj_normalized'
                            }

                            val_loss_dict, _ = val_loss_fn(
                                model, 
                                val_batch_dict, 
                                val_subset.dataset,
                                hard_conds=hard_conds
                            )
                            val_loss_batch = sum(loss.mean() for loss in val_loss_dict.values())
                            val_losses.append(val_loss_batch.item())
                        
                        val_loss_avg = sum(val_losses) / len(val_losses)
                        validation_losses_l.append(val_loss_avg)
                        
                        if train_steps_current % steps_til_summary == 0:
                            print(f"Validation loss: {val_loss_avg:.6f}")
                        
                        # Log validation to wandb
                        if WANDB_AVAILABLE and wandb.run is not None:
                            wandb.log({
                                'val/loss': val_loss_avg,
                                'val/step': train_steps_current,
                            }, step=train_steps_current)
                        
                        if early_stopper_patience > 0 and early_stopper.early_stop(val_loss_avg):
                            print("Early stopping triggered")
                            stop_training = True
                    
                    model.train()

                # Store training loss
                train_losses_l.append(train_loss_batch.item())

                ####################################################################################################
                # SAVING
                if (steps_til_checkpoint is not None) and (train_steps_current % steps_til_checkpoint == 0):
                    # save models
                    save_models_to_disk([(model, 'model'), (ema_model, 'ema_model')],
                                        epoch, train_steps_current, checkpoints_dir)
                    save_losses_to_disk(train_losses_l, validation_losses_l, checkpoints_dir)

                pbar.update(1)
                train_steps_current += 1

                if stop_training or (max_steps is not None and train_steps_current == max_steps):
                    break

            if stop_training or (max_steps is not None and train_steps_current == max_steps):
                break

        # Update ema model at the end of training
        if ema_model is not None and ema is not None:
            if train_steps_current < step_start_ema:
                # Reset EMA parameters
                ema_model.load_state_dict(model.state_dict())
            else:
                # Final EMA update
                ema.update_model_average(ema_model, model)

        # Save model at end of training
        save_models_to_disk([(model, 'model'), (ema_model, 'ema_model')],
                            epoch, train_steps_current, checkpoints_dir)
        save_losses_to_disk(train_losses_l, validation_losses_l, checkpoints_dir)

        # Finish wandb run
        if WANDB_AVAILABLE and wandb.run is not None:
            wandb.finish()

        print(f'\n------- TRAINING FINISHED -------')
        