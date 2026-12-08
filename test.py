import glob, numpy as np, zarr, pyarrow.parquet as pq, os
z = zarr.open(os.path.expanduser("~/resip_data/one_leg_teleop_low/success.zarr"), mode="r")
ends = z["episode_ends"][:]; t0 = np.r_[0, ends[:-1]]
pp, rs = z["parts_poses"][:], z["robot_state"][:]
print("theirs  ee   ", rs[t0, 0:3].mean(0))
print("theirs  top  ", pp[t0, 0:3].mean(0), " leg4", pp[t0, 28:31].mean(0))

rows = [pq.read_table(f).to_pandas() for f in glob.glob("data/furniture_one_leg_resip/data/*/*.parquet")]
import pandas as pd; d = pd.concat(rows); s = np.stack(d[d.frame_index == 0]["observation.state_abs"].to_numpy())
print("ours    ee   ", s[:, 0:3].mean(0))
print("ours    top  ", s[:, 16:19].mean(0), " leg4", s[:, 52:55].mean(0))
