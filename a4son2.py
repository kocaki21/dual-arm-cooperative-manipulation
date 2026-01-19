import numpy as np
import mujoco
import mujoco.viewer
import os

# Load XML 
XML_PATH = "a4new.xml"  
dirname = os.path.dirname(__file__)
XML_PATH = os.path.join(dirname, XML_PATH)

# Simulation parameters
dt = 0.001     # integration timestep [s]
steps = 7000   # total simulation steps

def get_dof_indices(model, joint_names):
    
    #Convert a list of joint names to their DOF indices in MuJoCo's velocity vector.
    #In MuJoCo model.nv is the number of velocity DoFs
    #and model.jnt_dofadr[jid] gives the starting index in qvel for that joint
    
    dofs = []
    for jn in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        dofs.append(model.jnt_dofadr[jid])
    return np.array(dofs, dtype=int)

def calc_site_jacobian_6d(model, data, site_name, dof_idx):
    
    #MuJoCo internally uses integer IDs instead of string names 
    # so we convert the site name to its corresponding ID in order to 
    # access kinematic quantities such as position and Jacobian
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    jacp = np.zeros((3, model.nv))  # linear part
    jacr = np.zeros((3, model.nv))  # angular part
    mujoco.mj_jacSite(model, data, jacp, jacr, sid) #computes the linear and angular Jacobian of a site

    Jv = jacp[:, dof_idx]          # 3x7
    Jw = jacr[:, dof_idx]          # 3x7
    return np.vstack((Jw, Jv))     # 6x7

def damped_pinv(A, damping=1e-4):
    #Damped least squares pseudo inverse.
    #pseudo inverse can lead to very large joint velocities 
    #when the robot approaches singular configurations.
    #This improves numerical stability near singular configurations.
    
    m, n = A.shape
    if m <= n:
        return A.T @ np.linalg.inv(A @ A.T + damping * np.eye(m))
    else:
        return np.linalg.inv(A.T @ A + damping * np.eye(n)) @ A.T

def integrate_qpos_for_joints(model, data, joint_names, dtheta):
    #updates the joint positions of the robot by
    #integrating the joint angle increments computed by the inverse kinematics
    #Integrate joint positions (qpos) for named joints by adding dtheta.
    # This is a simple Euler integration in configuration space.
    
    for i, jn in enumerate(joint_names): #joint_names: panda1_joint1 ....
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn) #converts the joint name string into its internal joint ID
        qadr = model.jnt_qposadr[jid]       # index in qpos for this joint
        data.qpos[qadr] += float(dtheta[i]) # dtheta[i] is angle increment for ith joint

def clamp_norm(v, vmax): #Helps prevent commanding unrealistically large velocities.
    # hız vektörü kısıtlayıcısı
    n = np.linalg.norm(v)
    if n > vmax:
        return v * (vmax / (n + 1e-12))
    return v

# Main simulation
def main():
    # Load MuJoCo model + data
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data  = mujoco.MjData(model)

    # Reset simulation state to a predefined keyframe ("home")
    #kid converts the keyframe name home into its corresponding integer id
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, kid)
    mujoco.mj_forward(model, data)  # compute derived quantities

    # Two robots: joint and site names
    joints1 = [f"panda1_joint{i}" for i in range(1, 8)]
    joints2 = [f"panda2_joint{i}" for i in range(1, 8)]
    dof1 = get_dof_indices(model, joints1)  #Converts joint names into velocity-space indices
    dof2 = get_dof_indices(model, joints2)

    # End-effector sites 
    ee_site1 = "panda1_attachment_site"
    ee_site2 = "panda2_attachment_site"

    # Target sites on the box 
    tgt_site1 = "box_front_site"
    tgt_site2 = "box_back_site"

    # Mocap box body setup
    # In XML, the box body must have: mocap="true"
    box_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "box") 
    #Locates the box body in the model
    #Retrieves its mocap index
    mocap_id = model.body_mocapid[box_bid]
    if mocap_id < 0:
        raise RuntimeError("Body 'box' must have mocap=\"true\" in the XML.")

    # Controller parameters
    damping = 1e-3             # DLS damping in pseudo-inverse
    safety_joint_step = 0.02   # per step clamp for joint angle updates

    # gain for position locking
    Kp_pos = 14.0              # rigidity of position servo at the end-effector
    grasp_eps = 0.04           # distance threshold for detecting a successful grasp

    # Clamp EE velocity commands
    #Prevent unstable motions
    v_lin_max = 2.0            # max linear speed 
    w_ang_max = 2.5            # max angular speed 

    # Box coupling parameters that prevents box runaway
    # After grasp, pull box toward the midpoint of the two EEs:
    K_box_center = 0.20        

    # If robots lag behind (large error), slow the commanded box motion:
    err_slow = 0.06            # defines when box motion should slow down
    min_speed_scale = 0.05     # prevents the box from stopping completely
    grasped = False            # becomes True once both EEs are close enough

    # Initial box pose
    #Places the box at a reachable position
    box_pos = np.array([0.0, 0.45, 0.5])      # x, y, z positions of box
    data.mocap_pos[mocap_id] = box_pos
    data.mocap_quat[mocap_id] = np.array([1, 0, 0, 0])  # identity quaternion

    # Viewer loop 
    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Set camera for a nice view
        viewer.cam.distance = 3.5
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -25
        viewer.cam.lookat[:] = [0, 0, 0.6]

        for k in range(steps):
            
            # Apply mocap pose for the box
            #Updates the box position
            #Recomputes all kinematics
            data.mocap_pos[mocap_id] = box_pos
            data.mocap_quat[mocap_id] = np.array([1, 0, 0, 0])

            # Forward kinematics update
            mujoco.mj_forward(model, data)

            #Read EE + target site positions 
           
            ee1_sid  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_site1)
            ee2_sid  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_site2)
            tgt1_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tgt_site1)
            tgt2_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tgt_site2)

            #Extracts world-frame positions of robot end-effectors and box target sites
            x_ee1  = data.site_xpos[ee1_sid].copy()
            x_ee2  = data.site_xpos[ee2_sid].copy()
            x_tgt1 = data.site_xpos[tgt1_sid].copy()
            x_tgt2 = data.site_xpos[tgt2_sid].copy()

            # Position errors (target - current)
            #Measures how far each robot is from its grasp point
            e1 = x_tgt1 - x_ee1
            e2 = x_tgt2 - x_ee2

            # Grasp detection:
            # Once both robots are close enough, the system switches to grasped mode
            #This enables box motion

            if (np.linalg.norm(e1) < grasp_eps) and (np.linalg.norm(e2) < grasp_eps):
                grasped = True
            
            #sinusoidal movement
            """A = 0.6              # maximum speed [m/s]
            #T = 4.0              # period [s]
            #omega = 2*np.pi / T  # angular frequency [rad/s]

            # Time = k*dt  k increments every step
            #vy = A * np.sin(omega * k * dt) """

            # We generate a periodic Y-direction velocity command:
            # Before grasp, we do not move the box so robots can catch it
            # After grasp, we move the box :
            # a pull it toward gripper midpoint 
            # b slow it down if tracking error grows 
           
            traj = [
                np.array([0.0,  0.6, 0.0]),  # forward (+Y)
                np.array([0.0,  0.6, 0.0]),  # forward (+Y)
                np.array([0.0,  0.0, 0.0]),  # stop
                np.array([0.0, -0.6, 0.0]),  # backward (-Y)
                np.array([0.0, -0.6, 0.0]),  # backward (-Y)
                np.array([0.0,  0.0, 0.0]),  # stop
            ]

            steps_per_phase = 500                       # number of sim steps per phase
            idx = (k // steps_per_phase) % len(traj)    # phase index 
            box_vel_cmd = traj[idx]                     # commanded box velocity 

            if grasped:
                # Midpoint of the two end-effectors (where the box center should be)
                mid = 0.5 * (x_ee1 + x_ee2)

                # Pull box center toward midpoint to keep object between grippers
                box_pos = box_pos + K_box_center * (mid - box_pos)

                # If either robot lags behind, reduce the box velocity automatically
                err = max(np.linalg.norm(e1), np.linalg.norm(e2))
                speed_scale = np.clip(
                    1.0 - (err / (err_slow + 1e-12)),
                    min_speed_scale,
                    1.0
                )

                # Apply scaled box motion
                box_pos = box_pos + speed_scale * box_vel_cmd * dt
            else:
                # Before grasp:
                #  keep the box fixed so the robots can approach and align
                pass

            # 6D velocity command for each robot 
            # V = [w; v] where:
            #   w = desired angular velocity  (we set to zeros here)
            #   v = desired linear velocity
            # We combine:
            # - Feedforward term (v_ff): when grasped, follow box velocity
            # - Feedback term: Kp_pos * position_error to lock the grasp
            
            v_ff = (box_vel_cmd if grasped else np.zeros(3)) 
            # v_ff makes the end-effector move with the box once grasped.
            #Kp_pos * e is a proportional controller that drives the 
            # end-effector toward its target site on the box.
            v1 = v_ff + Kp_pos * e1
            v2 = v_ff + Kp_pos * e2
            
            # Clamp to avoid unrealistic commands
            v1 = clamp_norm(v1, v_lin_max)
            v2 = clamp_norm(v2, v_lin_max)

            # No orientation control (angular velocity is zero)
            w1 = np.zeros(3)
            w2 = np.zeros(3)
            w1 = clamp_norm(w1, w_ang_max) # same as v1 and v2
            w2 = clamp_norm(w2, w_ang_max)

            V1 = np.hstack((w1, v1))  # [wx wy wz vx vy vz]
            V2 = np.hstack((w2, v2))    #np.hstack is used for assemble the 6d velocity vector

            # Jacobian IK: qdot = J^+ V  -> integrate qpos
            J1 = calc_site_jacobian_6d(model, data, ee_site1, dof1)
            J2 = calc_site_jacobian_6d(model, data, ee_site2, dof2)

            qd1 = damped_pinv(J1, damping=damping) @ V1 #Jacobian based inverse kinematics
            qd2 = damped_pinv(J2, damping=damping) @ V2 
            #damped pseudo-inverse is used to ensure numerical stability near singularities

            # Euler time integration (with per step safety clamp)
            #Joint velocities are integrated using explicit Euler integration.
            #Per step limits prevent abrupt joint motion.
            dtheta1 = np.clip(dt * qd1, -safety_joint_step, safety_joint_step)
            dtheta2 = np.clip(dt * qd2, -safety_joint_step, safety_joint_step)

            # Updating joint positions
            # The computed joint increments are directly applied to qpos
            integrate_qpos_for_joints(model, data, joints1, dtheta1)
            integrate_qpos_for_joints(model, data, joints2, dtheta2)

            # Update kinematics after changing qpos
            mujoco.mj_forward(model, data)

            # Rendering
            viewer.sync()

if __name__ == "__main__":
    main()
