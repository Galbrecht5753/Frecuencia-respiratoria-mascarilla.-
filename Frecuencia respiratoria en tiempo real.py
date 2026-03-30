import asyncio
import struct
import matplotlib.pyplot as plt
import numpy as np
import math
from bleak import BleakClient, BleakScanner
import time
from scipy.signal import find_peaks

sensor_target_name = "BreathSensor-056" 
CHARACTERISTIC_UUID = "D973F2E1-B19E-11E2-9E96-0800200C9A67"

data = {"counter": [], "T_in": [], "P_in": [], "rH_in": [], "timestamp": []}
connected_client = None

rpm_buffer = []

def Obt_kernel(TamVent, sigma):
    #Tiene que ser impar 
    if TamVent % 2 == 0:
        TamVent += 1
    
    #cuantos mira pa atras y aadelante
    radio = (TamVent - 1) // 2

    # donde se guardan los pesos 
    kernel = []


    for i in range(TamVent):
        x = i - radio
        peso = math.exp(-(x**2) / (2 * sigma**2))
        kernel.append(peso)

    return kernel, radio

def smoothdatapy(data, TamVent, sigma):
    kernel, radio = Obt_kernel(TamVent, sigma)
    n = len(data)
    SenalFilt = []
    
    for i in range(n):
        val_sum = 0.0
        peso_sum = 0.0
        
        # Iterar sobre la ventana
        for k in range(-radio, radio + 1):
            vecino_id = i + k
            
            # Verificar si tiene vecinos :)
            if 0 <= vecino_id < n:
                w = kernel[k + radio]
                val_sum += data[vecino_id] * w
                peso_sum += w
        
        # Normalizamos
        SenalFilt.append(val_sum / peso_sum)
        
    return SenalFilt


def notification_handler(sender, data_in):
    try:
        counter = data_in[1]
        T_in = struct.unpack('>I', data_in[2:6])[0] / 100
        P_in = (struct.unpack('>I', data_in[6:10])[0] / 256) + 26700
        rH_in = struct.unpack('>I', data_in[10:14])[0] / 1024
        
        current_time = time.time()
        
        data["counter"].append(counter)
        data["T_in"].append(T_in)
        data["P_in"].append(P_in)
        data["rH_in"].append(rH_in)
        data["timestamp"].append(current_time)
        
    except Exception as e:
        print(f"Error decode: {e}")

async def main_realtime(duration=60):
    global connected_client
    
    print("Escaneando...")
    device = await BleakScanner.find_device_by_filter(
        lambda d, ad: d.name and sensor_target_name in d.name
    )

    if not device:
        print(f"No se encontró {sensor_target_name}")
        return

    print(f"Conectando a {device.name}...")
    async with BleakClient(device.address) as client:
        connected_client = client
        await client.start_notify(CHARACTERISTIC_UUID, notification_handler)
        print("¡Conectado!")

        # Cofiguramso los graficos 
        plt.ion() 
        fig, axs = plt.subplots(3, 1, figsize=(8, 10))
        
        # Grafico de la RPM
        Barra_rpm = axs[0].bar(['Tiempo Real'], [0], color='yellow', edgecolor='black', width=0.4)
        axs[0].set_ylim(0, 120) 
        axs[0].set_ylabel("RPM")
        axs[0].grid(axis='y', linestyle='--', alpha=0.7)
        axs[0].set_title("Calibrando...", fontweight='bold')
        
        # Grafico de la presion 
        pre_cruda, = axs[1].plot([], [], color='gray', alpha=0.4, label='Cruda')
        pre_filt, = axs[1].plot([], [], color='blue', linewidth=2, label='Presión Inv.')
        pre_peaks, = axs[1].plot([], [], 'rv', label='Peaks') 
        axs[1].legend(loc='upper right', fontsize='small')
        axs[1].set_ylabel("Pa")

        # Grafico de al humedad 
        hum_cruda, = axs[2].plot([], [], color='green', alpha=0.5, label='Humedad')
        hum_filt, = axs[2].plot([], [], color='darkgreen', linewidth=1.5, label='Hum. Filtrada')
        hum_peaks, = axs[2].plot([], [], 'mv', label='Peaks Humedad')
        axs[2].legend(loc='upper right', fontsize='small')
        axs[2].set_ylabel("%")

        start_time = time.time()
        
        # Sacamos los datros en tiempo real
        while (time.time() - start_time) < duration:

            # Necesitamos datos suficientes para ver dos peaks 
            if len(data["P_in"]) > 50:
                
                # Ventana un poco más larga para asegurar capturar varios ciclos para el promedio
                window_size = 300 
                
                # Extraigo datos Y teimpos de la ventana actual
                presion = list(data["P_in"][-window_size:])
                hum = list(data["rH_in"][-window_size:])
                temp = list(data["timestamp"][-window_size:]) 
                
                # Aplicamos mis creaciones 
                p_filt = smoothdatapy(presion, TamVent=5, sigma=3)

            
                p_filt_np = np.array(p_filt)
                
                # Invierto para comparar con la huemedad 
                promedio_p = np.mean(p_filt_np)
                p_final = (p_filt_np - promedio_p) * -1 
                p_NF_centrada = np.array(presion) - np.mean(presion)
                
                # Detectar peaks 
                peaks_p, _ = find_peaks(p_final, distance=4, prominence=20)

                h_filt = smoothdatapy(hum, TamVent=10, sigma=1.0)
                h_filt_np = np.array(h_filt)
                peaks_h, _ = find_peaks(h_filt_np, distance=10, prominence=0.2)

                # Calculo la RPM

                rpm_actual = 0
                
                # Necesito dos peaks minimo 
                if len(peaks_p) >= 2:

                    # Obtengo en que tiempo son 
                    tempos_peaks = [temp[i] for i in peaks_p]
                    
                    # Calculo la dif de estos 
                    intervalos = np.diff(tempos_peaks)
                    
                    # Les saco promedio a las dif 
                    Prom_inter = np.mean(intervalos)
                    
                    # Aplico formula para sacar rpm 
                    if Prom_inter > 0:
                        raw_rpm = 60 / Prom_inter
                        
                        # Eliminar posibles ruidos en la deteccion
                        if 4 < raw_rpm < 60:
                            rpm_buffer.append(raw_rpm)
                
                # Solo calculo la RPM con las ultimas 5 muestras 
                if len(rpm_buffer) > 5:
                    rpm_buffer.pop(0)
                
                # Muestro el valor 
                if rpm_buffer:
                    rpm_actual = np.mean(rpm_buffer)
                else:
                    rpm_actual = 0

                
                # Actualizamos los graficos 
                
                # RPM
                Barra_rpm[0].set_height(rpm_actual)
                
                # Le cambio el color para que sea mas bonito
                color_barra = 'yellow'
                if rpm_actual < 10 or rpm_actual > 25: color_barra = 'orange' 
                Barra_rpm[0].set_color(color_barra)
                Barra_rpm[0].set_edgecolor('black')

                axs[0].set_title(f"RPM Preciso: {rpm_actual:.1f}", fontweight='bold', fontsize=14)

                # Preion 
                x_axis = np.arange(len(p_final))
                pre_cruda.set_data(x_axis, p_NF_centrada)
                pre_filt.set_data(x_axis, p_final)
                pre_peaks.set_data(peaks_p, p_final[peaks_p]) if len(peaks_p) > 0 else pre_peaks.set_data([], [])
                
                ymax_p = np.max(np.abs(p_final)) + 15 if len(p_final) > 0 else 100
                axs[1].set_ylim(-ymax_p, ymax_p)
                axs[1].set_xlim(0, len(x_axis))

                # Humedad
                hum_cruda.set_data(x_axis, hum) 
                hum_filt.set_data(x_axis, h_filt_np) 
                hum_peaks.set_data(peaks_h, h_filt_np[peaks_h]) if len(peaks_h) > 0 else hum_peaks.set_data([], [])

                if len(h_filt_np) > 0:
                    h_min, h_max = np.min(h_filt_np), np.max(h_filt_np)
                    axs[2].set_ylim(h_min - 0.5, h_max + 0.5)
                axs[2].set_xlim(0, len(x_axis))

                fig.canvas.draw()
                fig.canvas.flush_events()
            
            await asyncio.sleep(0.05)

        print("Finalizado.")
        plt.ioff()
        plt.show()

if __name__ == "__main__":
    asyncio.run(main_realtime(60))
