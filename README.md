# Monzabj Face Editor

Hace la cara de una persona para **PES 2021** y **Football Life** a partir de fotos o de un video, y la instala en el jugador que elijas. Para Linux.

![La ventana principal](imagenes/ventana.png)

*(La persona de las capturas no existe: está inventada para mostrar la app.)*

## Instalar

```bash
curl -fsSL https://raw.githubusercontent.com/monzabj/monzabj-face-editor/main/instalar.sh | bash
```

Sirve para cualquier Linux de 64 bits (Intel o AMD), no pide contraseña y siempre pone la última versión. Después aparece en el menú como **Monzabj Face Editor**. Queda todo en `~/.local/share/monzabj-face-editor`, unos 500 MB.

**Hace falta** el juego con Sider y un pack de caras. Football Life ya trae las dos cosas. La primera vez la app busca el juego sola y se prepara en menos de un minuto.

**Actualizar:** cuando hay una versión nueva aparece un botón abajo a la derecha. También se puede correr de nuevo el comando de arriba. Tus personas y respaldos no se tocan.

**Desinstalar:**

```bash
bash ~/.local/share/monzabj-face-editor/programa/actual/instalar.sh --desinstalar
```

## Usar

1. **Nueva persona** y agregá fotos o un video. También se pueden pegar con Ctrl+V.
2. Arriba, en **Reemplaza a**, buscá al jugador por nombre, equipo o ID.
3. **Armar cara.** Tarda entre 1 y 3 minutos, o hasta 5 con el motor de detalle.
4. Retocá lo que quieras con los controles de la derecha, comparando con la foto.
5. **Instalar en el juego**, con el juego cerrado. En **Qué instalar** elegís si va la cara, la miniface o las dos. Lo que había antes se guarda y se puede volver.

### Qué fotos sirven

- Entre 10 y 15: de frente, de costado y de perfil, serio, con los ojos abiertos y buena luz.
- Que no sean todas selfies de muy cerca, porque deforman la cara.
- **Lo mejor es un video dando la vuelta entera a la cabeza**, de 20 a 30 segundos y a un metro, empezando y terminando de frente. De ahí salen también las orejas, la nuca y el corte.

### Motor de detalle

La casilla **Motor de detalle** usa [HRN](https://github.com/youngLBW/HRN), un programa de otros autores que arma la cara en 3D a partir de las fotos. Se nota sobre todo en ojos, nariz, boca y perfil. La primera vez la app lo baja de las páginas de sus autores: son 1 GB de descarga y 2 GB en el disco. Después suma un minuto o dos por cara y anda sin placa de video.

Con fotos de personas suele parecerse bastante más. Con caras hechas por computadora no: ahí la app sola midió un poco mejor. Si dudás, duplicá la persona y probá de las dos formas.

Es opcional y **solo para uso personal**: incluye el Basel Face Model, que no permite uso comercial.

### La miniface

![Editar la miniface](imagenes/miniface.png)

**Editar la miniface...** la arma con una foto, con el modelo 3D o con una imagen tuya ya lista, y muestra al lado la que hay hoy en el juego. Le saca el fondo y la encuadra como las del juego; después la podés mover, agrandar o aclarar.

Para cambiar **solo la miniface** de un jugador no hace falta armar la cara: creá la persona, agregá una foto, elegí a quién reemplaza y tocá **Instalar solo la miniface**.

### El pelo

![Elegir el corte](imagenes/cortes.png)

**Elegir el corte mirando** pone varios cortes del juego en la cara de la persona, al lado de su foto. Podés pedir más parecidos al que te gusta, o tomar lo de arriba de uno, los costados de otro y la nuca de otro.

### Más de una versión

**Duplicar...** hace una copia de la persona para probar otro corte u otros retoques. Con **Con otra versión** se ven las dos juntas y giran a la vez.

![Dos versiones juntas](imagenes/versiones.png)

### Pasarle una cara a otro

**Archivo → Compartir esta cara** guarda un `.zip` con la cara armada y la miniface, sin tus fotos. El otro la pone con **Juego → Instalar una cara que me pasaron** y elige a qué jugador reemplaza. También acepta caras sueltas bajadas de internet, si el `.zip` trae una sola.

Si actualizás el juego o el pack de caras, **Juego → Instalar de nuevo todas las personas** las vuelve a poner.

## Lo que hay que saber

- La forma sale con un error típico de alrededor de 1 mm, medido con caras conocidas del juego.
- El pelo siempre sale de cortes que ya existen en tu juego. Con pelo muy largo o un corte raro puede que el automático no acierte: ahí conviene elegirlo a mano.
- Se probó con Football Life 2027. Con otras versiones debería andar, pero no está probado.
- La primera vez que instalás una cara, la app agrega su carpeta en `sider.ini` y guarda una copia del original en `respaldos/sider`.
- Todo se hace en tu computadora: las fotos no se suben a ningún lado. La app solo se conecta a GitHub para ver si hay una versión nueva, y a las páginas del motor de detalle si pedís bajarlo.

¿Algo no anda? Menú **Ayuda → Avisar de un problema**.

## Para el que quiera meter mano

Es Python con NumPy y Tk, más un archivo en C (`motor/rapido.c`) para lo pesado. `ventana.py` es la ventana, `motor/trabajo.py` arma la cara, `motor/luz.py` separa la piel de la luz, `motor/detalle.py` y `motor/registro.py` manejan el motor de detalle y `motor/servidor.py` contesta las vistas.

```bash
python pruebas/probar.py          # pruebas que no necesitan el juego
herramientas/compilar.sh          # recompila la parte en C en un contenedor
herramientas/empaquetar.sh        # arma el paquete en dist/
```

Licencia [MIT](LICENSE). Lo que es de otros autores está en [NOTICE.md](NOTICE.md). No tiene relación con Konami ni con el equipo de Football Life.
