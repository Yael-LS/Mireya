from app.agent import memory_header

# 13 de diciembre, 1:30 a. m. en México (7:30 UTC).
TOLD = "2026-12-13T07:30:00+00:00"


def test_ayer_del_recuerdo_queda_anclado_al_dia_en_que_se_conto():
    header = memory_header({"section": "Nuevo recuerdo", "created_at": TOLD, "text": "Ayer finalmente mi predicción se cumplió."})
    assert "contado el 13 de diciembre de 2026" in header
    assert "«hoy» es el 13 de diciembre de 2026" in header
    assert "el 12 de diciembre de 2026" in header


def test_sin_palabras_relativas_no_agrega_nota():
    header = memory_header({"section": "Nuevo recuerdo", "created_at": TOLD, "text": "Me gusta ver el cielo."})
    assert header == "Nuevo recuerdo · contado el 13 de diciembre de 2026"


def test_palabra_dentro_de_otra_no_cuenta():
    # «hoyuelos» no es «hoy».
    header = memory_header({"section": "Nuevo recuerdo", "created_at": TOLD, "text": "Tiene hoyuelos."})
    assert "«hoy»" not in header


def test_fecha_de_cuando_paso_se_respeta():
    header = memory_header({"section": "Nuevo recuerdo", "happened_on": "2026-09-17", "created_at": TOLD, "text": "Hoy me gradué."})
    assert header == "Nuevo recuerdo · pasó el 17 de septiembre de 2026"
