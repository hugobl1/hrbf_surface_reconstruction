import numpy as np
from .camera import Camera
import glfw

class FPCameraControls:

    def __init__(self):
        self.camera = Camera()
        self.move_speed = 2.0
        self.min_move_speed = 0.005
        self.max_move_speed = 100.0
        self.boost_multiplier = 4.0
        self.precision_multiplier = 0.2
        self.mouse_sensitivity = 0.1
        self.yaw = 0.0
        self.pitch = 0.0
        self.keys_pressed = set()
        self.prev_x = 0
        self.prev_y = 0
        self.dx=0
        self.dy=0
        self.perform_tracking = False
        self.prev_t = 0.0

        # Axes locaux de la caméra
        self.forward = None
        self.right = None
        self.up = None

    def adjust_speed(self, wheel_steps):
        """Scale navigation speed exponentially for coarse or fine inspection."""
        self.move_speed *= 1.25 ** float(wheel_steps)
        self.move_speed = float(np.clip(
            self.move_speed, self.min_move_speed, self.max_move_speed
        ))

    def handle_key_event(self, key, state):
        if state == "pressed":
            self.keys_pressed.add(key)
        elif state == "released" and key in self.keys_pressed:
            self.keys_pressed.remove(key)

    
    def start_tracking(self, x, y):
        self.prev_x = x
        self.prev_y = y
        #Init yaw and pitch to the current direction of the camera
        direction = self.camera.look_at - self.camera.eye
        # direction = direction / np.linalg.norm(direction)

        # self.yaw = np.degrees(np.arctan2(direction[1], direction[0]))
        # self.pitch = np.degrees(np.arcsin(direction[2]))

        # self.perform_tracking = True
    
        self.forward = direction / np.linalg.norm(direction)
        # Définir le vecteur up
        self.up = self.camera.up / np.linalg.norm(self.camera.up)
        # Calculer le vecteur right
        self.right = np.cross(self.forward, self.up)
        self.right /= np.linalg.norm(self.right)
        self.perform_tracking = True

    def handle_mouse_motion(self, x, y):
        if not self.perform_tracking:
            return
        self.dx += x - self.prev_x
        self.dy += y - self.prev_y
        self.prev_x = x
        self.prev_y = y

    def rotation_matrix(self, axis, theta):
        """
        Crée une matrice de rotation autour d'un axe donné par un angle theta (en radians).
        Utilise la formule de Rodrigues.
        """
        axis = axis / np.linalg.norm(axis)
        a = np.cos(theta / 2.0)
        b, c, d = -axis * np.sin(theta / 2.0)
        return np.array([
            [a*a + b*b - c*c - d*d, 2*(b*c - a*d),     2*(b*d + a*c)],
            [2*(b*c + a*d),     a*a + c*c - b*b - d*d, 2*(c*d - a*b)],
            [2*(b*d - a*c),     2*(c*d + a*b),     a*a + d*d - b*b - c*c]
        ])
    
    def update_rotation(self):
        if self.dx == 0 and self.dy == 0:
            return False

        # Appliquer les rotations basées sur les axes locaux
        yaw_angle = self.dx * self.mouse_sensitivity
        pitch_angle = self.dy * self.mouse_sensitivity

        # Créer les matrices de rotation
        R_yaw = self.rotation_matrix(self.up, np.radians(yaw_angle))
        R_pitch = self.rotation_matrix(self.right, np.radians(pitch_angle))

        # Appliquer la rotation yaw
        self.forward = R_yaw @ self.forward
        self.right = R_yaw @ self.right
        # L'up vector reste inchangé lors du yaw
        # self.up = R_yaw @ self.up  # Si besoin de mise à jour, décommentez

        # Appliquer la rotation pitch
        self.forward = R_pitch @ self.forward
        self.up = R_pitch @ self.up
        # Le right vector reste inchangé lors du pitch
        # self.right = R_pitch @ self.right  # Si besoin de mise à jour, décommentez

        # Normaliser les vecteurs pour éviter l'accumulation d'erreurs
        self.forward /= np.linalg.norm(self.forward)
        self.up /= np.linalg.norm(self.up)
        self.right = np.cross(self.forward, self.up)
        self.right /= np.linalg.norm(self.right)

        # Limiter le pitch pour éviter les retournements
        # Calculer l'angle de pitch actuel
        pitch = np.degrees(np.arcsin(self.forward[2]))
        pitch = np.clip(pitch, -89.0, 89.0)

        # Si le pitch dépasse les limites, réajuster la forward et up vectors
        if pitch != np.degrees(np.arcsin(self.forward[2])):
            # Calculer l'angle de correction
            correction_angle = pitch - np.degrees(np.arcsin(self.forward[2]))
            # Appliquer une rotation corrective autour de l'axe right
            R_correction = self.rotation_matrix(self.right, np.radians(correction_angle))
            self.forward = R_correction @ self.forward
            self.up = R_correction @ self.up

            # Normaliser après correction
            self.forward /= np.linalg.norm(self.forward)
            self.up /= np.linalg.norm(self.up)

        # Mettre à jour le look_at basé sur la nouvelle forward vector
        self.camera.look_at = self.camera.eye + self.forward

        # Réinitialiser les deltas de la souris
        self.dx = 0
        self.dy = 0

        return True

    def update_movement(self):
        now = glfw.get_time()
        dt = 0.0 if self.prev_t == 0.0 else min(now - self.prev_t, 0.1)
        self.prev_t = now

        direction = self.camera.look_at - self.camera.eye
        direction = direction / np.linalg.norm(direction)
        up = self.camera.up / np.linalg.norm(self.camera.up)
        right = np.cross(direction, up)
        right_norm = np.linalg.norm(right)
        if right_norm > 1e-8:
            right /= right_norm

        movement = np.zeros(3, dtype=np.float64)
        movement += direction * (
            float(glfw.KEY_W in self.keys_pressed)
            - float(glfw.KEY_S in self.keys_pressed)
        )
        movement += right * (
            float(glfw.KEY_D in self.keys_pressed)
            - float(glfw.KEY_A in self.keys_pressed)
        )
        movement += up * (
            float(glfw.KEY_E in self.keys_pressed)
            - float(glfw.KEY_Q in self.keys_pressed)
        )

        movement_norm = np.linalg.norm(movement)
        if movement_norm <= 1e-8 or dt <= 0.0:
            return False

        # Normalizing keeps diagonal navigation at the same speed.
        movement /= movement_norm
        speed = self.move_speed
        if glfw.KEY_LEFT_SHIFT in self.keys_pressed or glfw.KEY_RIGHT_SHIFT in self.keys_pressed:
            speed *= self.boost_multiplier
        if glfw.KEY_LEFT_CONTROL in self.keys_pressed or glfw.KEY_RIGHT_CONTROL in self.keys_pressed:
            speed *= self.precision_multiplier

        delta = movement * speed * dt
        self.camera.eye += delta
        self.camera.look_at += delta
        return True
    
    def update(self):
        update = self.update_movement()
        update = self.update_rotation() or update
        return update


            
