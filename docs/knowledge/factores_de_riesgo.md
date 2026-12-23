# Factores de riesgo observados en los datos
Fuente: consultas SQL del proyecto sobre Telco Customer Churn (7,043 clientes, churn global 26.54 %).

## Contrato mes a mes (Month-to-month) con fibra óptica (Fiber optic)
<!-- aplica: Contract=Month-to-month; InternetService=Fiber optic -->
El contrato mes a mes (Month-to-month) combinado con internet de fibra óptica (Fiber optic) tiene un churn de 54.61 %, unas 2.06 veces el promedio global (26.54 %). Es el segmento con más abandono entre los analizados.

## Antigüedad y clientes nuevos (tenure)
<!-- aplica: tenure<=12 -->
Más de la mitad de las bajas (55.5 %) ocurre durante el primer año de antigüedad (tenure). Un cliente con pocos meses de antigüedad, o clasificado como cliente nuevo (6 meses o menos), pertenece al grupo donde se concentran las bajas.

## Método de pago con cheque electrónico (Electronic check)
<!-- aplica: PaymentMethod=Electronic check -->
El pago con cheque electrónico (Electronic check, PaymentMethod) es el método con más churn en los tres tipos de contrato; en contrato mes a mes llega a 53.73 %.

## Ingreso mensual en cuentas que se dieron de baja
<!-- aplica: Contract=Month-to-month -->
Los clientes con contrato mes a mes (Month-to-month) concentran el 46.97 % de su ingreso mensual en cuentas que se dieron de baja. Es el segmento donde más ingreso recurrente está en riesgo.

## Contratos largos (One year, Two year)
<!-- aplica: Contract=One year|Two year -->
Los contratos de uno o dos años (One year, Two year, Contract) tienen mucho menos abandono que el contrato mes a mes en este conjunto de datos: 11.27 % y 2.83 %, frente a 42.71 % en mes a mes (Month-to-month).
