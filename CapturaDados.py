import cv2
import numpy as np
import math
import pyzed.sl as sl

# =======================
# Parte genérica: captura
# =======================
class SensorCamera:
    """
    Classe genérica para qualquer câmera com IMU.
    Deve implementar o método get_frame_quat() -> (frame, quaternion)
    """

    def get_frame_quat(self):
        """
        Retorna:
            frame: numpy array da imagem
            quat: lista [x, y, z, w] representando a orientação
        """
        raise NotImplementedError("Este método deve ser implementado na subclasse.")


# =======================
# Implementação ZED como exemplo
# =======================
class ZEDCamera(SensorCamera):
    def __init__(self, resolution=sl.RESOLUTION.HD1200, fps=60):
        self.zed = sl.Camera()
        self.init_params = sl.InitParameters()
        self.init_params.camera_resolution = resolution
        self.init_params.camera_fps = fps
        self.init_params.coordinate_units = sl.UNIT.METER
        self.init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
        self.init_params.depth_mode = sl.DEPTH_MODE.NEURAL_PLUS

        if self.zed.open(self.init_params) != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError("Erro ao abrir ZED")

        self.runtime = sl.RuntimeParameters()
        self.image = sl.Mat()
        self.sensors = sl.SensorsData()

    def get_frame_quat(self):
        if self.zed.grab(self.runtime) == sl.ERROR_CODE.SUCCESS:
            self.zed.retrieve_image(self.image, sl.VIEW.LEFT)
            frame = self.image.get_data()  # BGRA

            self.zed.get_sensors_data(self.sensors, sl.TIME_REFERENCE.CURRENT)
            imu = self.sensors.get_imu_data()
            quat = imu.get_pose().get_orientation().get()  # [x, y, z, w]

            return frame, quat
        else:
            return None, None

    def close(self):
        self.zed.close()


# =======================
# Funções de utilidade
# =======================
def quat_to_yaw(quat):
    """Converte quaternion [x, y, z, w] em yaw (graus)"""
    x, y, z, w = quat
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    return math.degrees(math.atan2(siny_cosp, cosy_cosp))


def estabiliza_frame(frame, yaw):
    """Aplica rotação inversa e mantém bordas pretas."""
    h, w = frame.shape[:2]

    # Converte BGRA para BGR se necessário
    if frame.shape[2] == 4:
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    else:
        frame_bgr = frame

    # Roda a imagem e deixa bordas pretas
    M = cv2.getRotationMatrix2D((w/2, h/2), yaw, 1.0)
    stabilized = cv2.warpAffine(
        frame_bgr,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    return stabilized, frame_bgr


# =======================
# Main loop
# =======================
def main():
    cam = ZEDCamera(resolution=sl.RESOLUTION.HD1080, fps=30)

    try:
        while True:
            frame, quat = cam.get_frame_quat()
            if frame is None:
                continue

            yaw = quat_to_yaw(quat)
            stabilized, original = estabiliza_frame(frame, yaw)

            scale = 0.5  # 50% do tamanho original
            original_small = cv2.resize(original, (0, 0), fx=scale, fy=scale)
            stabilized_small = cv2.resize(stabilized, (0, 0), fx=scale, fy=scale)

            cv2.imshow("Original", original_small)
            cv2.imshow("Estabilizado", stabilized_small)

            if cv2.waitKey(1) == 27:  # ESC para sair
                break

    except KeyboardInterrupt:
        print("Finalizando...")

    cam.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
