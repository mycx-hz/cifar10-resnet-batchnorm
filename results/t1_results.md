| run | model | params_M | best_acc | final_acc | epochs | sec_per_epoch | optimizer | activation | loss |
|---|---|---|---|---|---|---|---|---|---|
| act_gelu | resnet18 | 11.17 | 94.04 | 94.04 | 40 | 3.8 | sgd | gelu | ce |
| act_leakyrelu | resnet18 | 11.17 | 93.67 | 93.54 | 40 | 3.7 | sgd | leakyrelu | ce |
| act_relu | resnet18 | 11.17 | 93.73 | 93.72 | 40 | 3.9 | sgd | relu | ce |
| loss_ce | resnet18 | 11.17 | 94.29 | 94.22 | 40 | 3.8 | sgd | relu | ce |
| loss_labelsmooth | resnet18 | 11.17 | 93.73 | 93.71 | 40 | 3.9 | sgd | relu | ce |
| loss_mse | resnet18 | 11.17 | 93.85 | 93.85 | 40 | 3.9 | sgd | relu | mse |
| main_resnet18 | resnet18 | 11.17 | 95.07 | 94.97 | 80 | 3.8 | sgd | relu | ce |
| opt_adam | resnet18 | 11.17 | 92.41 | 92.41 | 40 | 3.8 | adam | relu | ce |
| opt_adamw | resnet18 | 11.17 | 92.61 | 92.59 | 40 | 3.9 | adamw | relu | ce |
| opt_custom_adam | resnet18 | 11.17 | 92.98 | 92.98 | 40 | 4.4 | custom_adam | relu | ce |
| opt_custom_sgd | resnet18 | 11.17 | 93.64 | 93.64 | 40 | 4.0 | custom_sgd | relu | ce |
| opt_sgd | resnet18 | 11.17 | 93.9 | 93.9 | 40 | 3.8 | sgd | relu | ce |
| reg_wd0 | resnet18 | 11.17 | 91.62 | 91.62 | 40 | 3.9 | sgd | relu | ce |
| width_w32 | resnet18 | 2.8 | 93.09 | 93.09 | 40 | 3.6 | sgd | relu | ce |
| width_w64 | resnet18 | 11.17 | 94.05 | 94.03 | 40 | 3.8 | sgd | relu | ce |
