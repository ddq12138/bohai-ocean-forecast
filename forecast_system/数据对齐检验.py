import numpy as np

#4_4  39,39

# 读取numpy数组文件
data_80 = (np.load(f'/home/ai01/forecast_system/processed_data/dos/step3_processed/day_031.npy'))[39, 39]
print('80:', data_80)

data_avg = (np.load(f'/home/ai01/forecast_system/mean_data/dos_avg_array_80_min.npy'))[39, 39]
print('avg', data_avg)

data_deta = (np.load(f'/home/ai01/forecast_system/processed_data/dos/step4_deta/day_031.npy'))[39, 39]
print('deta', data_deta)

print('///////////////')

print(data_deta + data_avg == data_80)

print('///////////////')

data_80_sliced = (np.load(f'/home/ai01/forecast_system/processed_data/dos/step5_sliced/processed/4_4/day_031.npy'))[7, 7]
print('80_sliced:', data_80_sliced)
print(data_80 == data_80_sliced)


data_avg_sliced = (np.load(f'/home/ai01/forecast_system/processed_data/dos/step5_sliced/mean/4_4.npy'))[7, 7]
print('avg_sliced:', data_avg_sliced)
print(data_avg == data_avg_sliced)


data_deta_sliced = (np.load(f'/home/ai01/forecast_system/processed_data/dos/step5_sliced/deta/4_4/day_031.npy'))[7, 7]
print('deta_sliced:', data_deta_sliced)
print(data_deta == data_deta_sliced)

data_mode1 = (np.load(f'/home/ai01/forecast_system/processed_data/dos/step5_sliced/vmd/mode_1/4_4/day_031.npy'))[5, 5]
print('mode1:', data_mode1)

data_mode2 = (np.load(f'/home/ai01/forecast_system/processed_data/dos/step5_sliced/vmd/mode_2/4_4/day_031.npy'))[5, 5]
print('mode2:', data_mode2)

data_mode3 = (np.load(f'/home/ai01/forecast_system/processed_data/dos/step5_sliced/vmd/mode_3/4_4/day_031.npy'))[5, 5]
print('mode3:', data_mode3)


print('sum:', data_mode1 + data_mode2 + data_mode3, 'original:', data_deta)