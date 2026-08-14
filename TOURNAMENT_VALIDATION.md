# Tournament + Uniform Crossover Validasyonu

Bu deney, PATROL'un makaledeki GA algoritmasının yerine geçirilmemiştir.
Hocanın toplantıda tarif ettiği seçme, çaprazlama ve replacement davranışını
ayrı olarak doğrulamak için `tournament_uniform_experiment.py` içinde tutulur.

## Varsayılan deney

- Devre: c1908
- Range: low `[0, 0.1)`
- Rare profili: 1000 vektör, `profile_seed=14`, 104 rare net
- Bağımsız run: 10
- Başlangıç population: 100 benzersiz random individual
- Her run'daki iterasyon: 1000
- Tournament: population'dan 6 farklı index; fitness'ı en yüksek iki parent
- Crossover: uniform, tek child
- Replacement: child fitness kötü parent fitness'ından büyük/eşitse kötü parent değişir
- Best update: child fitness mevcut best fitness'tan kesin büyükse güncellenir

## Packed integer gösterimi

Her birey 32-bit integer bloklarıyla tutulur:

```text
word_count = ceil(input_count / 32)
word_id    = bit_index >> 5
bit_id     = bit_index & 31
```

c1908 33 girişli olduğu için her individual iki integer kullanır. Uniform
crossover rastgele bit maskesi ile yapılır:

```text
child = (parent1 & mask) | (parent2 & ~mask)
```

Maskenin 1 olan bitleri parent1'den, 0 olan bitleri parent2'den seçer.

## İki farklı ölçü

- `best_fitness`: tek bir individual'ın aktive ettiği rare-net sayısı.
- `distinct_activated / 104`: population'daki bütün bireylerin birleşimde
  aktive ettiği farklı rare-net sayısı. Defterdeki `80/104` benzeri ifade
  bu ikinci ölçüdür.

## Çalıştırma

Zaman tabanlı seed:

```bash
python3 tournament_uniform_experiment.py c1908.bench --range low
```

Tekrarlanabilir sabit seed:

```bash
python3 tournament_uniform_experiment.py c1908.bench --range low --seed 1786448834
```

## Çıktılar

`validation/tournament/c1908_low/` altında:

- `summary.csv`: 10 run özeti
- `run_XX_initial_population.csv`: kaydedilen 100 başlangıç bireyi ve fitness
- `run_XX_iterations.csv`: 1000 tournament/crossover/replacement adımı
- `run_XX_final_population.csv`: final population ve fitness

## Uygulama notu

Başlangıç population'ı kesinlikle benzersizdir. Evrim sırasında da child zaten
population'da varsa duplicate olarak reddedilir; böylece population bir küme
olarak benzersiz kalır. Eşit fitness'lı parentlarda toplantı pseudocode'una göre
ikinci parent `bad_parent` kabul edilir.
