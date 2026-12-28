"""Matched training/execution primitives for contact-sensitive stage-2 refinement.

Geometry refers to the URDF wrist, not an instrumented fingertip or contact force.
"""

import jax
import jax.numpy as jnp


def prefix_mask(reference, steps):
    return (jnp.arange(reference.shape[1])[None, :, None] >= steps).astype(reference.dtype)


def conditioned_reference(reference, mask, prefix_value=0.):
    # Cached RTC prefixes can contain future human commands. Do not let the actor read them.
    return reference * mask + jnp.asarray(prefix_value) * (1 - mask)


def executed_action(prediction, reference, mask, gain, limit):
    delta = gain * (prediction - reference) * mask
    if limit is not None:
        delta = jnp.clip(delta, -limit, limit)
    # Preserve committed commands, gesture and all padded action dimensions.
    delta = delta.at[..., 6:].set(0)
    return reference + delta


def wrist_pose(action, state, geometry):
    q = (action[..., :6] + 1) * .5 * geometry["action_scale"] + geometry["action_lo"]
    q += ((state[..., :6] + 1) * .5 * geometry["state_scale"] + geometry["state_lo"])[:, None, :]
    pose = jnp.broadcast_to(jnp.eye(4), (*q.shape[:-1], 4, 4))
    for i in range(6):
        axis = geometry["axes"][i]
        x, y, z = axis
        cross = jnp.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        c, s = jnp.cos(q[..., i])[..., None, None], jnp.sin(q[..., i])[..., None, None]
        rotation = c * jnp.eye(3) + (1 - c) * jnp.outer(axis, axis) + s * cross
        transform = jnp.broadcast_to(jnp.eye(4), pose.shape).at[..., :3, :3].set(rotation)
        # TensorFloat32 is fine for the MLP but loses orthogonality after six
        # transforms, corrupting millimetre pose losses and angle diagnostics.
        pose = jnp.matmul(jnp.matmul(pose, geometry["origins"][i], precision=jax.lax.Precision.HIGHEST),
                          transform, precision=jax.lax.Precision.HIGHEST)
    return pose


def imitation_loss(prediction, reference, target, state, intervened, valid, settings, *, successful=None):
    """Match the executed gain/clip, XYZ and orientation; normalize by valid timesteps."""
    actual = executed_action(prediction, reference, settings["mask"], settings["gain"], settings["limit"])
    human = intervened.astype(bool)
    imitate = human if successful is None else successful.astype(bool)
    target = jnp.where(imitate[:, None, None], target, reference)
    pred_pose, target_pose = (wrist_pose(a, state, settings["geometry"]) for a in (actual, target))
    joint_error = jnp.mean(jnp.square(actual[..., :6] - target[..., :6]), axis=-1)
    xyz_error = jnp.sum(jnp.square((pred_pose[..., :3, 3] - target_pose[..., :3, 3]) / .01)
                        * settings["xyz_axis_weights"], axis=-1)
    # Frobenius rotation loss is smooth at zero and at pi, unlike an acos angle loss.
    rotation_error = jnp.sum(jnp.square(pred_pose[..., :3, :3] - target_pose[..., :3, :3]), axis=(-2, -1))
    weights = valid * settings["mask"][..., 0]
    weights *= jnp.where(human, settings["human_weight"], 1.)[:, None]
    total = joint_error + settings["xyz_weight"] * xyz_error + settings["rotation_weight"] * rotation_error
    loss = jnp.sum(total * weights) / jnp.maximum(weights.sum(), 1.)
    return loss, actual
