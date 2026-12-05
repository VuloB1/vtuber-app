# VTuber App

Runtime de escritorio para animar un avatar VRM con tracking facial y enviarlo a OBS. El proyecto combina un renderizador nativo en Rust con un rastreador de webcam en Python.

## Funciones actuales

- Carga y renderiza modelos VRM con expresiones, materiales MToon y física SpringBone.
- Recibe tracking por UDP en formato iFacialMocap. El puerto predeterminado es `49983`.
- Puede generar tracking facial desde una webcam con MediaPipe y reenviarlo al runtime.
- Permite ajustar encuadre, tamaño y frecuencia de salida, y editar parámetros de sombra por material. Los ajustes se guardan por avatar.
- Envía la imagen a OBS mediante Spout2 o una fuente de navegador servida solo en `127.0.0.1`.

La interfaz está en desarrollo. El estado guardado en este repo incluye el panel lateral con pestañas, vista previa con la proporción del lienzo de OBS y tamaño de salida ajustable.

## Contenido del repositorio

- `vtuber-runtime/`: aplicación Rust con `wgpu` y `egui`, carga VRM, animación, tracking y salidas para OBS.
- `vtuber-runtime/spout/`: código de Spout2 incluido para compilar el emisor.
- `tracker/`: rastreador de webcam y el modelo `face_landmarker.task` que MediaPipe necesita.

El avatar VRM personal usado para pruebas no está incluido. Indica la ruta a un modelo tuyo al iniciar el runtime. Las carpetas `target/`, `.venv/` y cachés son generadas localmente y no forman parte del respaldo.

## Requisitos

- Windows x64.
- Rust estable y Cargo.
- Visual Studio Build Tools con el componente de C++ para compilar el puente de Spout2.
- Python 3.14 para el rastreador de webcam.
- Una GPU compatible con `wgpu`.
- OBS y el plugin Spout2 para usar la salida Spout.

## Preparación

Desde la raíz del repositorio, crea el entorno del rastreador e instala sus dependencias:

```powershell
py -3.14 -m venv tracker\.venv
tracker\.venv\Scripts\python.exe -m pip install -r tracker\requirements.txt
```

Compila e inicia el runtime con la ruta a tu avatar:

```powershell
cargo run --release --manifest-path vtuber-runtime\Cargo.toml -- --vrm "C:\Avatares\mi-modelo.vrm" --webcam --spout "VTuber App" --stream 8765 --stream-size 1280x720
```

La primera compilación de Rust puede tardar porque descarga y compila las dependencias. Para la salida de navegador, agrega `http://127.0.0.1:8765/` como fuente de navegador en OBS. Para usar Spout, selecciona el emisor `VTuber App` con el plugin Spout2.

Si usas iFacialMocap en un teléfono, inicia el runtime sin `--webcam`, configura la app para enviar al IP del PC y usa el puerto `49983` (o define otro con `--port`). La casilla de webcam del panel inicia y detiene el rastreador de MediaPipe.

## Opciones útiles

- `--vrm <ruta>`: modelo que se va a cargar; es obligatorio.
- `--webcam`: activa el rastreador de webcam al iniciar.
- `--spout <nombre>`: crea un emisor Spout2 con ese nombre.
- `--stream <puerto>`: habilita la fuente de navegador local.
- `--stream-size WxH`: define el tamaño de salida, por ejemplo `1920x1080`.
- `--stream-fps N`: limita los cuadros por segundo de las salidas.
- `--port <puerto>`: cambia el puerto UDP de tracking.
- `--gpu <texto>`: elige una GPU por parte de su nombre.
- `--bg transparent|green|magenta|blue|#rrggbb`: selecciona el fondo.

Para ver las opciones disponibles, revisa la línea de uso al inicio de `vtuber-runtime/src/main.rs`.
