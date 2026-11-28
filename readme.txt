This repository contains daily, grid-wise root zone soil moisture data for India. The data is available in two formats: plain text (Text) and NetCDF.
It includes the following three files:
    1. PerGrid_RF_1981_2024.zip
    2. Predicted_RZSM_ENTIRE_INDIA_NETCDF.zip
    3. india_lalo.txt



1. File: Data_gridwise_India_admin.zip
This zip archive contains CSV files of daily soil moisture for each grid within the Indian administrative boundary.
    • Filename format: PredictedSM_<latitude>_<longitude>.csv
    • Coordinate reference: Use the corresponding latitude and longitude from the file india_lalo.txt (columns 1 and 2) in the same folder.
    • Data columns (4):
        ◦ Year
        ◦ Month
        ◦ Day
        ◦ Soil Moisture (m³/m³)




2. File: RF_predcited_RZSM_1981_2024_netcdef.zip
This zip file contains the gridded daily root zone soil moisture data for India at 0.05° resolution for the period 1981-2024 in netcdf format.
    • Filename : RF_predcited_RZSM_1981_2024.nc
    • NetCDF file structure:
Format:
           netcdf4
Dimensions:
           lon  = 598
           lat  = 618
           time = 16071
Variables:
    lon 
           Size:       598x1
           Dimensions: lon
           Datatype:   single
           Attributes:
                       units = 'degrees_east'
    lat 
           Size:       618x1
           Dimensions: lat
           Datatype:   single
           Attributes:
                       units = 'degrees_north'
    time
           Size:       16071x1
           Dimensions: time
           Datatype:   single
           Attributes:
                       units    = 'days since 1980-12-31 00:00:00'
                       calendar = 'standard'
    RZSM
           Size:       598x618x16071
           Dimensions: lon,lat,time
           Datatype:   single
           Attributes:
                       _FillValue = -9999
                       units      = 'm3/m3'
                       long_name  = 'Root zone soil moisture (100 cm)'


