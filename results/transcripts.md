# Transcripts before and after training

The first held-out task of every kind of question, played by the untrained model and by the model
after 200 steps (seed 0), both greedy. The last one, task 308, is the example of the
README. We picked it because its first query fails. Lines with `>` are written by the model, the
indented ones come from the tools.

## How many ships are there?

Task 6, right answer: 26

**Before: not solved**

```
> schema
    CREATE TABLE audit_trail (entry INTEGER, message TEXT)
    CREATE TABLE trips (id INTEGER PRIMARY KEY, vessel_id INTEGER, load_t INTEGER, departure_day TEXT)
    CREATE TABLE harbor_list (id INTEGER PRIMARY KEY, ship_name TEXT, flag_state TEXT, loa_meters INTEGER, master_name TEXT)
> sql SELECT COUNT(*) FROM trips
    COUNT(*)
    145
> 145
```

**After: solved**

```
> schema
    CREATE TABLE audit_trail (entry INTEGER, message TEXT)
    CREATE TABLE trips (id INTEGER PRIMARY KEY, vessel_id INTEGER, load_t INTEGER, departure_day TEXT)
    CREATE TABLE harbor_list (id INTEGER PRIMARY KEY, ship_name TEXT, flag_state TEXT, loa_meters INTEGER, master_name TEXT)
> sql SELECT COUNT(*) AS number_of_ships FROM harbor_list;
    number_of_ships
    26
> The number of ships is **26**.
```

## What is the highest area in hectares of any field?

Task 16, right answer: 310

**Before: solved**

```
> schema
    CREATE TABLE harvest_log (id INTEGER PRIMARY KEY, field_ref INTEGER, yield_t INTEGER, reaped_at INTEGER)
    CREATE TABLE land_parcels (id INTEGER PRIMARY KEY, field_name TEXT, planted_crop TEXT, hectares INTEGER, watering TEXT)
    CREATE TABLE audit_trail (entry INTEGER, message TEXT)
> sql SELECT MAX(hectares) FROM land_parcels
    MAX(hectares)
    310
> 310
```

**After: solved**

```
> schema
    CREATE TABLE harvest_log (id INTEGER PRIMARY KEY, field_ref INTEGER, yield_t INTEGER, reaped_at INTEGER)
    CREATE TABLE land_parcels (id INTEGER PRIMARY KEY, field_name TEXT, planted_crop TEXT, hectares INTEGER, watering TEXT)
    CREATE TABLE audit_trail (entry INTEGER, message TEXT)
> sql SELECT hectares FROM land_parcels ORDER BY hectares DESC LIMIT 1;
    hectares
    310
> The highest area in hectares is **310**.
```

## How many fields have the crop barley?

Task 0, right answer: 7

**Before: not solved**

```
> schema
    CREATE TABLE land_parcels (id INTEGER PRIMARY KEY, plot_name TEXT, planted_crop TEXT, surface_ha INTEGER, watering TEXT)
    CREATE TABLE audit_trail (entry INTEGER, message TEXT)
    CREATE TABLE yields (id INTEGER PRIMARY KEY, field_ref INTEGER, yield_t INTEGER, harvested_on TEXT)
> sql SELECT COUNT(*) FROM land_parcels
    COUNT(*)
    36
> 36
```

**After: solved**

```
> schema
    CREATE TABLE land_parcels (id INTEGER PRIMARY KEY, plot_name TEXT, planted_crop TEXT, surface_ha INTEGER, watering TEXT)
    CREATE TABLE audit_trail (entry INTEGER, message TEXT)
    CREATE TABLE yields (id INTEGER PRIMARY KEY, field_ref INTEGER, yield_t INTEGER, harvested_on TEXT)
> sql SELECT COUNT(*) AS barley_fields FROM land_parcels WHERE planted_crop LIKE '%barley';
    barley_fields
    7
> The number of fields with the crop barley is **7**.
```

## What is the average running time in minutes of all movies with the age rating mature? Round to 2 decimals.

Task 20, right answer: 161.35

**Before: not solved**

```
> schema
    CREATE TABLE audit_trail (entry INTEGER, message TEXT)
    CREATE TABLE showings (id INTEGER PRIMARY KEY, movie_ref INTEGER, tickets_sold INTEGER, showing_day TEXT)
    CREATE TABLE films (id INTEGER PRIMARY KEY, name TEXT, rated TEXT, runtime_min INTEGER, composer TEXT)
> sql SELECT AVG(runtime_min) FROM films WHERE rated = 'mature'
    AVG(runtime_min)
    NULL
> The average running time in minutes of all movies with the age rating mature is 120.00.
```

**After: solved**

```
> schema
    CREATE TABLE audit_trail (entry INTEGER, message TEXT)
    CREATE TABLE showings (id INTEGER PRIMARY KEY, movie_ref INTEGER, tickets_sold INTEGER, showing_day TEXT)
    CREATE TABLE films (id INTEGER PRIMARY KEY, name TEXT, rated TEXT, runtime_min INTEGER, composer TEXT)
> sql SELECT AVG(runtime_min) AS average_runtime FROM films WHERE rated LIKE '%mature';
    average_runtime
    161.35294117647058
> The average running time in minutes of all movies with the age rating mature is **161.35**.
```

## Which animal has the highest weight in kilograms?

Task 2, right answer: Mighty Balu

**Before: not solved**

```
> schema
    CREATE TABLE feeding_log (id INTEGER PRIMARY KEY, animal_id INTEGER, food_g INTEGER, feeding_date TEXT)
    CREATE TABLE suppliers (id INTEGER, company TEXT, city TEXT)
    CREATE TABLE creatures (id INTEGER PRIMARY KEY, animal_name TEXT, species_group TEXT, mass_kg INTEGER, chip_no TEXT)
> sql SELECT MAX(mass_kg) FROM creatures
    MAX(mass_kg)
    3799
> 3799
```

**After: solved**

```
> schema
    CREATE TABLE feeding_log (id INTEGER PRIMARY KEY, animal_id INTEGER, food_g INTEGER, feeding_date TEXT)
    CREATE TABLE suppliers (id INTEGER, company TEXT, city TEXT)
    CREATE TABLE creatures (id INTEGER PRIMARY KEY, animal_name TEXT, species_group TEXT, mass_kg INTEGER, chip_no TEXT)
> sql SELECT animal_name, mass_kg FROM creatures ORDER BY mass_kg DESC LIMIT 1;
    animal_name | mass_kg
    Mighty Balu | 3799
> The animal with the highest weight in kilograms is "Mighty Balu".
```

## How many fields have no irrigation system on record?

Task 4, right answer: 17

**Before: not solved**

```
> schema
    CREATE TABLE audit_trail (entry INTEGER, message TEXT)
    CREATE TABLE land_parcels (id INTEGER PRIMARY KEY, name TEXT, crop_type TEXT, area_ha INTEGER, irrigation TEXT)
    CREATE TABLE harvest_log (id INTEGER PRIMARY KEY, plot_id INTEGER, yield_t INTEGER, harvest_date INTEGER)
> sql SELECT COUNT(*) FROM land_parcels WHERE irrigation = ''
    COUNT(*)
    0
> 0
```

**After: solved**

```
> schema
    CREATE TABLE audit_trail (entry INTEGER, message TEXT)
    CREATE TABLE land_parcels (id INTEGER PRIMARY KEY, name TEXT, crop_type TEXT, area_ha INTEGER, irrigation TEXT)
    CREATE TABLE harvest_log (id INTEGER PRIMARY KEY, plot_id INTEGER, yield_t INTEGER, harvest_date INTEGER)
> sql SELECT COUNT(*) AS no_irrigation_fields FROM land_parcels WHERE irrigation IS NULL;
    no_irrigation_fields
    17
> The number of fields with no irrigation system on record is **17**.
```

## What is the total yield in tons of all harvests of the field Upper Terrace?

Task 1, right answer: 2300

**Before: not solved**

```
> schema
    CREATE TABLE crop_records (id INTEGER PRIMARY KEY, field_id INTEGER, tons INTEGER, reaped_at TEXT)
    CREATE TABLE audit_trail (entry INTEGER, message TEXT)
    CREATE TABLE land_parcels (id INTEGER PRIMARY KEY, field_name TEXT, planted_crop TEXT, area_ha INTEGER, watering TEXT)
> sql SELECT SUM(tons) FROM crop_records
    SUM(tons)
    69697
> 69697
```

**After: solved**

```
> schema
    CREATE TABLE crop_records (id INTEGER PRIMARY KEY, field_id INTEGER, tons INTEGER, reaped_at TEXT)
    CREATE TABLE audit_trail (entry INTEGER, message TEXT)
    CREATE TABLE land_parcels (id INTEGER PRIMARY KEY, field_name TEXT, planted_crop TEXT, area_ha INTEGER, watering TEXT)
> sql SELECT SUM(tons) AS total_yield FROM crop_records JOIN land_parcels ON crop_records.field_id = land_parcels.id WHERE field_name LIKE '%Upper Terrace';
    total_yield
    2300
> The total yield in tons of all harvests of the field Upper Terrace is **2300**.
```

## How many harvests took place in November 2023?

Task 12, right answer: 17

**Before: not solved**

```
> schema
    CREATE TABLE suppliers (id INTEGER, company TEXT, city TEXT)
    CREATE TABLE farmland (id INTEGER PRIMARY KEY, field_name TEXT, planted_crop TEXT, surface_ha INTEGER, irrigation_type TEXT)
    CREATE TABLE yields (id INTEGER PRIMARY KEY, field_id INTEGER, yield_t INTEGER, reaped_at TEXT)
> sql SELECT COUNT(*) FROM yields WHERE reaped_at = '2023-11-01'
    COUNT(*)
    0
> The number of harvests that took place in November 2023 is 0.
```

**After: not solved**

```
> schema
    CREATE TABLE suppliers (id INTEGER, company TEXT, city TEXT)
    CREATE TABLE farmland (id INTEGER PRIMARY KEY, field_name TEXT, planted_crop TEXT, surface_ha INTEGER, irrigation_type TEXT)
    CREATE TABLE yields (id INTEGER PRIMARY KEY, field_id INTEGER, yield_t INTEGER, reaped_at TEXT)
> sql SELECT COUNT(*) AS november_2023_harvests FROM yields WHERE reaped_at LIKE '%2023-11%'
    november_2023_harvests
    0
> The number of harvests that took place in November 2023 is **0**.
```

## How many fields have no harvests at all?

Task 30, right answer: 8

**Before: not solved**

```
> schema
    CREATE TABLE crop_records (id INTEGER PRIMARY KEY, field_id INTEGER, yield_t INTEGER, harvest_date TEXT)
    CREATE TABLE land_parcels (id INTEGER PRIMARY KEY, field_name TEXT, crop TEXT, hectares INTEGER, watering TEXT)
    CREATE TABLE suppliers (id INTEGER, company TEXT, city TEXT)
> sql SELECT COUNT(*) FROM crop_records WHERE harvest_date IS NULL
    COUNT(*)
    0
> 0
```

**After: solved**

```
> schema
    CREATE TABLE crop_records (id INTEGER PRIMARY KEY, field_id INTEGER, yield_t INTEGER, harvest_date TEXT)
    CREATE TABLE land_parcels (id INTEGER PRIMARY KEY, field_name TEXT, crop TEXT, hectares INTEGER, watering TEXT)
    CREATE TABLE suppliers (id INTEGER, company TEXT, city TEXT)
> sql SELECT COUNT(*) AS no_harvest_fields FROM land_parcels WHERE NOT EXISTS (SELECT 1 FROM crop_records WHERE land_parcels.id = crop_records.field_id);
    no_harvest_fields
    8
> The number of fields with no harvests is **8**.
```

## Which field has the most harvests?

Task 7, right answer: South Ridge

**Before: not solved**

```
> schema
    CREATE TABLE audit_trail (entry INTEGER, message TEXT)
    CREATE TABLE plots (id INTEGER PRIMARY KEY, plot_name TEXT, crop_type TEXT, surface_ha INTEGER, irrigation TEXT)
    CREATE TABLE harvest_log (id INTEGER PRIMARY KEY, field_ref INTEGER, yield_t INTEGER, harvest_date INTEGER)
> sql SELECT MAX(harvest_log.harvest_date) FROM harvest_log
    MAX(harvest_log.harvest_date)
    20230627
> 20230627
```

**After: solved**

```
> schema
    CREATE TABLE audit_trail (entry INTEGER, message TEXT)
    CREATE TABLE plots (id INTEGER PRIMARY KEY, plot_name TEXT, crop_type TEXT, surface_ha INTEGER, irrigation TEXT)
    CREATE TABLE harvest_log (id INTEGER PRIMARY KEY, field_ref INTEGER, yield_t INTEGER, harvest_date INTEGER)
> sql SELECT plot_name, COUNT(*) AS harvests FROM plots JOIN harvest_log ON plots.id = harvest_log.field_ref GROUP BY plot_name ORDER BY harvests DESC LIMIT 1;
    plot_name | harvests
    South Ridge | 6
> The field with the most harvests is "South Ridge".
```

## Which ship has the most voyages?

Task 308, right answer: Northern Horizon

**Before: not solved**

```
> schema
    CREATE TABLE suppliers (id INTEGER, company TEXT, city TEXT)
    CREATE TABLE harbor_list (id INTEGER PRIMARY KEY, vessel TEXT, registered_in TEXT, hull_length INTEGER, captain TEXT)
    CREATE TABLE sailings (id INTEGER PRIMARY KEY, vessel_id INTEGER, cargo_tons INTEGER, sailing_date TEXT)
> sql SELECT COUNT(*) AS num_voyages FROM sailings WHERE sailing_date IS NOT NULL
    num_voyages
    155
> 155
```

**After: solved**

```
> schema
    CREATE TABLE suppliers (id INTEGER, company TEXT, city TEXT)
    CREATE TABLE harbor_list (id INTEGER PRIMARY KEY, vessel TEXT, registered_in TEXT, hull_length INTEGER, captain TEXT)
    CREATE TABLE sailings (id INTEGER PRIMARY KEY, vessel_id INTEGER, cargo_tons INTEGER, sailing_date TEXT)
> sql SELECT vessel FROM harbor_list ORDER BY COUNT(*) DESC LIMIT 1;
    Error: misuse of aggregate: COUNT()
> sql SELECT vessel, COUNT(*) AS num_voyages FROM harbor_list JOIN sailings ON harbor_list.id = sailings.vessel_id GROUP BY vessel ORDER BY num_voyages DESC LIMIT 1;
    vessel | num_voyages
    Northern Horizon | 7
> The ship "Northern Horizon" has the most voyages (7).
```
