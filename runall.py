import subprocess

# scene = "small_city"
scenes = [ "small_city"] #coffee, "small_city"]
extract = False
runs = 3


if extract:
	args = ["--scene", f"{scene}"]
	script = "extract.py"
	print(f"Running {script}...")
	subprocess.run(["python", script] + args, check=True)
	print(f"Finished {script}.")
	print("")


script = "run.py"
for run in range(runs+1):
	for scene in scenes:
		args_slam_srgb = f"configs/rawslam/{scene}/{scene}.yaml"
		args_slam_raw_l1_mlp = f"configs/rawslam/{scene}/{scene}_raw_l1_mlp.yaml"
		args_slam_raw_l1 = f"configs/rawslam/{scene}/{scene}_raw_l1.yaml"
		args_slam_raw_logexp = f"configs/rawslam/{scene}/{scene}_raw_l1_logexp.yaml"

		if scene == "small_city":
			args = [args_slam_raw_logexp] #args_slam_raw_l1, args_slam_raw_l1_mlp]
		if scene == "nerdy_robot":
			args = [args_slam_srgb]

		for arg in args:
			arg = ["--config", arg]
			print(f"🚀 Running {script} in run num {run}...")
			subprocess.run(["python", script] + arg, check=True)
			print(f"Finished {script}.")
			print("")


