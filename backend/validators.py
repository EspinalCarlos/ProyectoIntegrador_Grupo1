from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image, UnidentifiedImageError


# VALIDACION GENERAL DE ARCHIVOS

def validar_archivo(archivo):

    if not isinstance(archivo, (str, Path)):
        raise ValueError(
            "La ruta del archivo no es valida."
        )

    ruta = Path(archivo)

    if not ruta.is_file():
        raise ValueError(
            f"El archivo no existe: {ruta.name}"
        )

    if ruta.stat().st_size == 0:
        raise ValueError(
            f"El archivo esta vacio: {ruta.name}"
        )

    return ruta


# VALIDACION DE IMAGENES

def validar_imagen(imagen):

    if imagen is None:
        return

    try:

        if isinstance(imagen, (str, Path)):

            ruta = validar_archivo(imagen)

            with Image.open(ruta) as archivo:

                archivo.load()

                ancho, alto = archivo.size

        elif isinstance(imagen, np.ndarray):

            if imagen.dtype != np.uint8:
                raise ValueError(
                    "La imagen debe utilizar formato uint8."
                )

            if imagen.ndim not in (2, 3):
                raise ValueError(
                    "Dimensiones de imagen incorrectas."
                )

            if imagen.ndim == 3:

                if imagen.shape[2] not in (3, 4):
                    raise ValueError(
                        "Numero de canales incorrecto."
                    )

            alto, ancho = imagen.shape[:2]

        elif isinstance(imagen, Image.Image):

            imagen.load()

            ancho, alto = imagen.size

        else:

            raise ValueError(
                "Formato de imagen no compatible."
            )

        if ancho <= 0 or alto <= 0:
            raise ValueError(
                "La imagen tiene dimensiones invalidas."
            )

    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        SyntaxError
    ) as error:

        raise ValueError(
            "La imagen esta danada o no es compatible."
        ) from error


# VALIDACION DE ARCHIVOS CSV

def validar_csv(
    archivo_csv,
    features,
    ventana,
    motor=None
):

    ruta = validar_archivo(archivo_csv)

    if ruta.suffix.lower() != ".csv":

        raise ValueError(
            "El archivo debe tener extension CSV."
        )

    try:

        datos = pd.read_csv(ruta)

    except (
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        UnicodeError,
        OSError
    ) as error:

        raise ValueError(
            "No se pudo leer el archivo CSV."
        ) from error

    if datos.empty:

        raise ValueError(
            "El CSV no contiene registros."
        )

    # COMPROBAR COLUMNAS REQUERIDAS

    columnas = ["unidad", "ciclo"] + list(features)

    faltantes = [
        columna
        for columna in columnas
        if columna not in datos.columns
    ]

    if faltantes:

        raise ValueError(
            f"Columnas faltantes en el CSV: {faltantes}"
        )

    # COMPROBAR VALORES NUMERICOS

    for columna in columnas:

        valores = pd.to_numeric(
            datos[columna],
            errors="coerce"
        )

        if not np.isfinite(
            valores.to_numpy(dtype=np.float64)
        ).all():

            raise ValueError(
                f"Valores invalidos en la columna: {columna}"
            )

        datos[columna] = valores

    # VALIDAR IDENTIFICADORES Y CICLOS

    for columna in ["unidad", "ciclo"]:

        valores = datos[columna].to_numpy()

        if (
            (valores <= 0).any()
            or (valores % 1 != 0).any()
        ):

            raise ValueError(
                f"La columna {columna} debe contener "
                "numeros enteros positivos."
            )

    # VALIDAR NUMERO DE MOTOR

    if motor is None:

        motor = int(datos["unidad"].iloc[0])

    else:

        try:

            numero_motor = float(motor)

            if (
                not np.isfinite(numero_motor)
                or numero_motor <= 0
                or not numero_motor.is_integer()
                or isinstance(motor, bool)
            ):

                raise ValueError

            motor = int(numero_motor)

        except (ValueError, TypeError):

            raise ValueError(
                "El numero de motor debe ser "
                "un entero positivo."
            )

    datos_motor = datos[
        datos["unidad"] == motor
    ].sort_values("ciclo")

    if datos_motor.empty:

        raise ValueError(
            f"El motor {motor} no existe en el CSV."
        )

    # VALIDAR CANTIDAD DE CICLOS

    if len(datos_motor) < ventana:

        raise ValueError(
            f"El motor {motor} necesita al menos "
            f"{ventana} ciclos. Solo contiene "
            f"{len(datos_motor)}."
        )

    # VALIDAR CICLOS DUPLICADOS

    if datos_motor["ciclo"].duplicated().any():

        raise ValueError(
            f"El motor {motor} contiene ciclos duplicados."
        )

    # VALIDAR CONTINUIDAD TEMPORAL

    ciclos = datos_motor["ciclo"].to_numpy()

    if (np.diff(ciclos) != 1).any():

        raise ValueError(
            f"Los ciclos del motor {motor} "
            "deben ser consecutivos."
        )

    # VALIDAR SENSORES

    sensores = datos_motor[list(features)].to_numpy(
        dtype=np.float64
    )

    if (
        np.abs(sensores) > np.finfo(np.float32).max
    ).any():

        raise ValueError(
            "Los sensores contienen valores fuera de rango."
        )

    # VALIDAR RUL REAL SI ESTA DISPONIBLE

    if "RUL" in datos_motor.columns:

        rul = pd.to_numeric(
            datos_motor["RUL"],
            errors="coerce"
        ).to_numpy(dtype=np.float64)

        if (
            not np.isfinite(rul).all()
            or (rul < 0).any()
        ):

            raise ValueError(
                "La columna RUL contiene valores invalidos."
            )

    return motor


# VALIDACION DE MODELOS SELECCIONADOS

def validar_modelos(
    modelo_visual,
    modelo_secuencial
):

    if modelo_visual not in ["transfer", "lora"]:

        raise ValueError(
            "Modelo visual no valido. "
            "Seleccione transfer o lora."
        )

    if modelo_secuencial not in [
        "rnn",
        "lstm",
        "gru"
    ]:

        raise ValueError(
            "Modelo secuencial no valido. "
            "Seleccione rnn, lstm o gru."
        )