from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .datos import codificar_historial


class PronosticoGRU(nn.Module):
    def __init__(self, ocultas):
        super().__init__()
        self.gru = nn.GRU(2, ocultas, batch_first=True)
        self.salida = nn.Linear(ocultas, 1)

    def forward(self, x):
        _, estado = self.gru(x)
        return self.salida(estado[-1]).squeeze(-1)


def ajustar(entrenamiento, validacion, config, parametros, con_mascara, semilla):
    torch.manual_seed(semilla)
    modelo = PronosticoGRU(config["ocultas"])

    def preparar(tabla):
        x = codificar_historial(tabla, config, parametros, con_mascara)
        y = ((tabla["observado"].to_numpy() - parametros["media"]) / parametros["escala"]).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)

    x_train, y_train = preparar(entrenamiento)
    x_val, y_val = preparar(validacion)
    orden = torch.Generator().manual_seed(semilla)
    lotes = DataLoader(TensorDataset(x_train, y_train), batch_size=config["lote"], shuffle=True, generator=orden)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=config["tasa_aprendizaje"])
    perdida = nn.MSELoss()
    mejor_mae = float("inf")
    historial = []
    inicio = perf_counter()
    for epoca in range(1, config["epocas"] + 1):
        modelo.train()
        suma = 0.0
        for x, y in lotes:
            optimizador.zero_grad()
            error = perdida(modelo(x), y)
            error.backward()
            optimizador.step()
            suma += error.item() * len(y)
        modelo.eval()
        with torch.inference_mode():
            mae = float((modelo(x_val) - y_val).abs().mean()) * parametros["escala"]
        historial.append({"epoca": epoca, "mse_train_normalizado": suma / len(y_train), "mae_validacion": mae})
        if mae < mejor_mae:
            mejor_mae, epoca_elegida = mae, epoca
            pesos = {nombre: valor.detach().clone() for nombre, valor in modelo.state_dict().items()}
    modelo.load_state_dict(pesos)
    return modelo.eval(), historial, epoca_elegida, mejor_mae, perf_counter() - inicio


@torch.inference_mode()
def pronosticar(modelo, tabla, config, parametros, con_mascara):
    x = codificar_historial(tabla, config, parametros, con_mascara)
    return modelo(torch.from_numpy(x)).numpy() * parametros["escala"] + parametros["media"]
