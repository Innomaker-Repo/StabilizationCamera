# StabilizationCamera
Código de estabilização de câmera para o projeto da Marinha

# Setup ROS2
-  camera_drivers.py : script a ser puxado por outros como biblioteca, ele contem uma função para tentar descobrir qual o modelo da camêra conectada
-  camera_publisher.py : puxa o driver adequado para camera detectada, lê os dados e publica nos tópicos adequados.
-  camera_stabilizer.py : lê os dados publicados nos tópicos, estabiliza o video ali contido com relação ao horizonte e publica em um novo tópico.
-  cam_stabv2 : implementação experimental de camera_stabilizer
