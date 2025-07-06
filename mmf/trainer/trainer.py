import os
import torch
import time
from tqdm import tqdm
from mmf.models.flow_matching.flow_matching_model import FlowMatchingModel
from mmf.utils.file_utils import create_dir
from mmf.losses.flow_matching_loss import FlowMatchingLoss
from torch_robotics.torch_utils.torch_utils import DEFAULT_TENSOR_ARGS, dict_to_device, to_numpy

class TimerCUDA:
    def __init__(self):
        self.start_time = None
        self.elapsed = 0
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed = time.time() - self.start_time

class EarlyStopper:
    def __init__(self, patience=1, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = float('inf')

    def early_stop(self, validation_loss):
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False

def save_models_to_disk(models, epoch, step, checkpoints_dir):
    for model, name in models:
        torch.save(model.state_dict(), os.path.join(checkpoints_dir, f'{name}_{epoch}_{step}.pth'))

def save_losses_to_disk(train_losses, val_losses, checkpoints_dir):
    torch.save({'train_losses': train_losses, 'val_losses': val_losses}, 
               os.path.join(checkpoints_dir, 'losses.pth'))

def train(model=None, train_dataloader=None, epochs=None, lr=None, steps_til_summary=None, model_dir=None, loss_fn=None,
          train_subset=None,
          summary_fn=None, steps_til_checkpoint=None,
          val_dataloader=None, val_subset=None,
          clip_grad=False,
          clip_grad_max_norm=1.0,
          val_loss_fn=None,
          optimizers=None, steps_per_validation=10, max_steps=None,
          use_amp=False,
          early_stopper_patience=-1,
          debug=False,
          tensor_args=DEFAULT_TENSOR_ARGS,
          **kwargs
          ):

    print(f'\n------- TRAINING STARTED -------\n')

    # Model optimizers
    if optimizers is None:
        optimizers = [torch.optim.Adam(lr=lr, params=model.parameters())]

    # Automatic Mixed Precision
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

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
    save_models_to_disk([(model, 'model')], 0, 0, checkpoints_dir)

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

                    # Compute losses
                    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                        train_losses, train_losses_info = loss_fn(model, train_batch_dict, train_subset.dataset)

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

                    scaler.update()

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
                            val_loss_dict, _ = val_loss_fn(model, val_batch_dict, val_subset.dataset)
                            val_loss_batch = sum(loss.mean() for loss in val_loss_dict.values())
                            val_losses.append(val_loss_batch.item())
                        
                        val_loss_avg = sum(val_losses) / len(val_losses)
                        validation_losses_l.append(val_loss_avg)
                        
                        if train_steps_current % steps_til_summary == 0:
                            print(f"Validation loss: {val_loss_avg:.6f}")
                        
                        if early_stopper.early_stop(val_loss_avg):
                            print("Early stopping triggered")
                            stop_training = True
                    
                    model.train()

                # Store training loss
                train_losses_l.append(train_loss_batch.item())

                ####################################################################################################
                # SAVING
                if (steps_til_checkpoint is not None) and (train_steps_current % steps_til_checkpoint == 0):
                    save_models_to_disk([(model, 'model')],
                                        epoch, train_steps_current, checkpoints_dir)
                    save_losses_to_disk(train_losses_l, validation_losses_l, checkpoints_dir)

                pbar.update(1)
                train_steps_current += 1

                if stop_training or (max_steps is not None and train_steps_current == max_steps):
                    break

            if stop_training or (max_steps is not None and train_steps_current == max_steps):
                break

        # Save model at end of training
        save_models_to_disk([(model, 'model')],
                            epoch, train_steps_current, checkpoints_dir)
        save_losses_to_disk(train_losses_l, validation_losses_l, checkpoints_dir)

        print(f'\n------- TRAINING FINISHED -------') 