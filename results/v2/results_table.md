| dataset                 | model      |   accuracy |   balanced_accuracy |   precision_macro |   recall_macro |   f1_macro |   roc_auc_ovr |
|:------------------------|:-----------|-----------:|--------------------:|------------------:|---------------:|-----------:|--------------:|
| chest_covid_radiography | simple_cnn |      0.733 |               0.738 |             0.747 |          0.738 |      0.731 |         0.925 |
| chest_covid_radiography | resnet18   |      0.902 |               0.903 |             0.908 |          0.903 |      0.904 |         0.985 |
| chest_tb                | simple_cnn |      0.93  |               0.916 |             0.922 |          0.916 |      0.919 |         0.977 |
| chest_tb                | resnet18   |      0.982 |               0.971 |             0.987 |          0.971 |      0.979 |         0.999 |
| brain_mri               | simple_cnn |      0.737 |               0.737 |             0.771 |          0.737 |      0.741 |         0.935 |
| brain_mri               | resnet18   |      0.973 |               0.973 |             0.974 |          0.973 |      0.973 |         0.999 |
| malaria_cells           | simple_cnn |      0.896 |               0.896 |             0.898 |          0.896 |      0.895 |         0.964 |
| malaria_cells           | resnet18   |      0.944 |               0.944 |             0.946 |          0.944 |      0.944 |         0.988 |