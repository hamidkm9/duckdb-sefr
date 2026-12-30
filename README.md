# SEFR for DuckDB

Train a classifier with one aggregate function over a table, then use it in SQL. The model is a small BLOB with the same bytes that the [SEFR C library](https://github.com/hamidkm9/sefr-c) and the [CircuitPython library](https://github.com/hamidkm9/CircuitPython_SEFR) save, so a model trained on a table of sensor readings can be loaded on a microcontroller, and a model a device saved can be used in a query.

It uses [SEFR](https://arxiv.org/abs/2006.04620), a linear classifier whose training keeps only per-class sums and the range of each feature. One pass over the rows trains it, the pass runs on every thread, and the partial models merge exactly. Multiclass problems use one-vs-rest, and an optional second pass (linear discriminant analysis on the class scores) often helps with three or more classes.

```sql
LOAD sefr;

CREATE TABLE model AS
SELECT sefr_fit(species, [sepal_length, sepal_width, petal_length, petal_width]) AS m
FROM iris;

SELECT sefr_predict(m, [5.1, 3.5, 1.4, 0.2]) FROM model;  -- 0
```

## Functions

| Function | Gives |
|---|---|
| `sefr_fit(label, features)` | Aggregate. A model (`BLOB`) of the rows, or NULL if they have fewer than two classes. |
| `sefr_refine(model, label, features)` | Aggregate. The model after the second pass over the same rows, or NULL if that pass cannot be solved. |
| `sefr_predict(model, features)` | The class (`INTEGER`) of a row. |
| `sefr_scores(model, features)` | The score of each class (`DOUBLE[]`); the highest one is the prediction. |
| `sefr_combine(model, model)` | One model of the rows both models learned. A NULL model counts as no rows. |

Labels are class numbers from 0 to 255 (`BIGINT`), or `BOOLEAN` for two classes with false as class 0. Features are a `DOUBLE[]` list of 1 to 65535 numbers, the same length in every row of a group. The model works in 32-bit floats, as it does on a microcontroller, so features must fit in a `FLOAT`. Rows with a NULL label or a NULL in their features are skipped, and NaN or infinite features are an error.

## One model per group

`sefr_fit` is an ordinary aggregate, so `GROUP BY` gives a model per group, in one pass:

```sql
CREATE TABLE models AS
SELECT device, sefr_fit(state, [temperature, humidity, vibration]) AS m
FROM readings
GROUP BY device;

SELECT r.time, r.device, sefr_predict(m, [temperature, humidity, vibration]) AS state
FROM readings r JOIN models USING (device);
```

On a laptop, 2,000,000 rows in 100,000 groups train in 0.1 s, and 4,000,000 rows train and refine in 0.3 s on one thread and 0.05 s on eight.

## The second pass

`sefr_refine` goes over the rows again with a trained model. On the Iris, Wine and Breast Cancer datasets, this is how many training rows each model gets right:

| Data | Rows | `sefr_fit` | `sefr_refine` |
|---|---|---|---|
| Iris | 150 | 135 | 147 |
| Wine | 178 | 173 | 173 |
| Breast Cancer | 569 | 520 | 527 |

```sql
CREATE TABLE refined AS
SELECT coalesce(sefr_refine((SELECT m FROM model), species, [sepal_length, sepal_width, petal_length, petal_width]),
                (SELECT m FROM model)) AS m
FROM iris;
```

The second pass needs rows of every class from 0 to the highest label, and every row of a group must use the same model. If its linear system cannot be solved in 32-bit floats, it returns NULL, and `coalesce` keeps the first model. When the class scores are nearly collinear (for example, when every feature carries the same signal), 32-bit floats can also make the second pass unstable, so compare both models on rows they did not learn from.

## Models on a microcontroller

`hex(m)` gives the bytes. In CircuitPython:

```python
from sefr import SEFR
model = SEFR.from_bytes(bytes.fromhex("53454652..."), n_features=4, n_classes=3)
```

In C, with the SEFR C library, put the bytes in an array and call `sefr_load(&model, data, sizeof data)`. Trained on the same rows in the same order, a model has the same bytes here, in sefr-c and in the CircuitPython library, and the tests check this.

## Building

You need CMake, make, a C compiler and Python 3 with venv. `make configure` sets up a Python environment in `configure/venv` with DuckDB and its test runner.

```shell
git clone --recurse-submodules https://github.com/hamidkm9/duckdb-sefr
cd duckdb-sefr
make configure
make release
make test_release
```

The extension is `build/release/sefr.duckdb_extension`. It is unsigned, so DuckDB loads it only with `allow_unsigned_extensions` set (the `-unsigned` flag of the command line client). It uses the stable C API of DuckDB 1.2, and the tests run on DuckDB 2.0.1.

`src/sefr.c` and `src/include/sefr.h` are copied from [sefr-c](https://github.com/hamidkm9/sefr-c) at commit 8990b9d. They are compiled without fused multiply-adds, so a model has the same bytes on every platform.

## Citation

Hamidreza Keshavarz, Mohammad Saniee Abadeh, Reza Rawassizadeh. *SEFR: A Fast Linear-Time Classifier for Ultra-Low Power Devices.* [arXiv:2006.04620](https://arxiv.org/abs/2006.04620), 2020.

## License

MIT. The test datasets in `test/data` are from the UCI Machine Learning Repository under CC BY 4.0; see the `.license` files next to them. `duckdb_capi/` holds the C API headers of DuckDB (MIT), and the build files come from DuckDB's [C extension template](https://github.com/duckdb/extension-template-c).
