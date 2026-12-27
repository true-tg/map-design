#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_geodata.py

Скрипт для подготовки автономного набора геоданных Украины и прилегающих
территорий для картографической подложки (без сторонних API в рантайме).

Выходные файлы (сохраняются в ./data/):
  - ukraine_admin.topojson  (ADM0, ADM1, ADM2 + Киев, Коцюбинское, Славутич)
  - occupied_zones.geojson  (Полигоны временно оккупированных территорий)
  - frontline.geojson       (Линия боевого соприкосновения / ЛБЗ)
  - cities.geojson          (Крупные города, областные и районные центры с рангом)

Зависимости:
  pip install geopandas shapely topojson requests pyogrio
"""

import argparse
import json
import logging
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import requests
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon
from shapely.ops import linemerge, polygonize, unary_union
import topojson as tp

# ---------------------------------------------------------------------------
# Конфигурация и константы
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("build_geodata")

CRS_WGS84 = "EPSG:4326"
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_sources"
OUTPUT_DIR = BASE_DIR / "data"

# Прямая ссылка на актуальный пакет OCHA HDX COD-AB для Украины (при необходимости можно переопределить)
HDX_UKR_ZIP_URL = (
    "https://data.humdata.org/dataset/d23f529d-0997-4b64-9a43-50a8b78052d4"
    "/resource/8343188d-15f0-4a8d-a285-0d1c587f966a/download/ukr_adm_sspe_20230201_shp.zip"
)

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

# Целевые анклавы и города со спецстатусом для точного выделения из OSM
SPECIAL_PLACES = [
    {"name_uk": "Київ", "name_en": "Kyiv", "osm_id": 421866, "admin_level": "4", "kind": "special_city"},
    {"name_uk": "Коцюбинське", "name_en": "Kotsiubynske", "osm_id": 2368846, "admin_level": "8", "kind": "enclave"},
    {"name_uk": "Славутич", "name_en": "Slavutych", "osm_id": 1762967, "admin_level": "6", "kind": "exclave"},
]


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

def ensure_directories() -> None:
    """Создает рабочие директории для исходников и итоговых данных."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def fix_geometries(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Исправляет невалидную геометрию (self-intersections, пустые полигоны)."""
    if gdf.empty:
        return gdf
    gdf = gdf.copy()
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    gdf["geometry"] = gdf["geometry"].buffer(0)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if gdf.crs is None:
        gdf = gdf.set_crs(CRS_WGS84)
    elif gdf.crs.to_string() != CRS_WGS84:
        gdf = gdf.to_crs(CRS_WGS84)
    return gdf.reset_index(drop=True)


def download_file(url: str, dest: Path, timeout: int = 120) -> bool:
    """Скачивает файл по URL с базовой обработкой ошибок."""
    try:
        logger.info(f"Загрузка {url} -> {dest.name}...")
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
        return True
    except requests.RequestException as exc:
        logger.warning(f"Не удалось скачать {url}: {exc}")
        return False


def format_size(size_bytes: int) -> str:
    """Форматирует размер файла в читаемый вид."""
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if size_bytes < 1024:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.2f} ТБ"


# ---------------------------------------------------------------------------
# 1. Загрузка административных границ (OCHA HDX)
# ---------------------------------------------------------------------------

def load_hdx_layer(level: int, local_dir: Path) -> Optional[gpd.GeoDataFrame]:
    """
    Ищет локальный файл уровня ADM{level} (GeoJSON или Shapefile) внутри local_dir.
    При необходимости распаковывает архив OCHA HDX.
    """
    patterns = [
        f"*adm{level}*.geojson",
        f"*adm{level}*.gpkg",
        f"*adm{level}*.shp",
    ]
    for pattern in patterns:
        matches = sorted(local_dir.rglob(pattern))
        if matches:
            logger.info(f"Чтение ADM{level} из {matches[0].name}")
            return fix_geometries(gpd.read_file(matches[0]))
    return None


def prepare_admin_boundaries(hdx_path: Optional[Path]) -> Dict[str, gpd.GeoDataFrame]:
    """
    Загружает ADM0, ADM1, ADM2 из локальной папки/архива или скачивает с HDX.
    """
    search_dir = hdx_path if hdx_path else RAW_DIR / "hdx"
    search_dir.mkdir(parents=True, exist_ok=True)

    # Проверка наличия распакованных файлов
    if load_hdx_layer(1, search_dir) is None:
        zip_candidates = list(search_dir.glob("*.zip"))
        if not zip_candidates:
            zip_dest = search_dir / "ukr_hdx_adm.zip"
            if download_file(HDX_UKR_ZIP_URL, zip_dest):
                zip_candidates = [zip_dest]
        for zf_path in zip_candidates:
            try:
                logger.info(f"Распаковка {zf_path.name}...")
                with zipfile.ZipFile(zf_path, "r") as zf:
                    zf.extractall(search_dir)
            except zipfile.BadZipFile as exc:
                logger.error(f"Поврежденный архив {zf_path}: {exc}")

    layers: Dict[str, gpd.GeoDataFrame] = {}
    for lvl in (0, 1, 2):
        gdf = load_hdx_layer(lvl, search_dir)
        if gdf is not None:
            # Стандартизация ключевых атрибутов
            cols_keep = [c for c in gdf.columns if c.upper().startswith(("ADM", "SHAPE", "NAME"))]
            if "geometry" not in cols_keep:
                cols_keep.append("geometry")
            layers[f"adm{lvl}"] = gdf[cols_keep]
        else:
            logger.warning(f"Слой ADM{lvl} не найден в {search_dir}.")

    return layers


# ---------------------------------------------------------------------------
# 2. Специальные города и анклавы (Киев, Коцюбинское, Славутич) через OSM
# ---------------------------------------------------------------------------

def overpass_relation_to_gdf(osm_id: int, meta: Dict) -> Optional[gpd.GeoDataFrame]:
    """
    Запрашивает relation из Overpass API и собирает валидный полигон (outer/inner).
    """
    query = f"""
    [out:json][timeout:60];
    relation({osm_id});
    out geom;
    """
    for endpoint in OVERPASS_ENDPOINTS:
        try:
            resp = requests.post(endpoint, data={"data": query}, timeout=65)
            resp.raise_for_status()
            data = resp.json()
            elements = data.get("elements", [])
            if not elements:
                continue

            rel = elements[0]
            outer_lines = []
            inner_lines = []

            for member in rel.get("members", []):
                if member.get("type") == "way" and "geometry" in member:
                    coords = [(pt["lon"], pt["lat"]) for pt in member["geometry"]]
                    if len(coords) >= 2:
                        if member.get("role") == "inner":
                            inner_lines.append(LineString(coords))
                        else:
                            outer_lines.append(LineString(coords))

            outer_polys = list(polygonize(linemerge(outer_lines))) if outer_lines else []
            if not outer_polys:
                continue

            geom = unary_union(outer_polys)
            if inner_lines:
                inner_polys = list(polygonize(linemerge(inner_lines)))
                if inner_polys:
                    geom = geom.difference(unary_union(inner_polys))

            return gpd.GeoDataFrame(
                [{
                    "name_uk": meta["name_uk"],
                    "name_en": meta["name_en"],
                    "osm_id": osm_id,
                    "kind": meta["kind"],
                    "geometry": geom,
                }],
                crs=CRS_WGS84,
            )
        except Exception as exc:
            logger.warning(f"Overpass ({endpoint}) для {meta['name_en']} ошибка: {exc}")
    return None


def fetch_special_places(local_geojson: Optional[Path] = None) -> gpd.GeoDataFrame:
    """
    Загружает полигоны Киева, Коцюбинского и Славутича из локального GeoJSON
    или через Overpass API.
    """
    if local_geojson and local_geojson.exists():
        logger.info(f"Загрузка анклавов из локального файла: {local_geojson}")
        return fix_geometries(gpd.read_file(local_geojson))

    cache_path = RAW_DIR / "special_places_cache.geojson"
    if cache_path.exists():
        logger.info(f"Использование кэша анклавов: {cache_path.name}")
        return fix_geometries(gpd.read_file(cache_path))

    logger.info("Запрос полигонов Киева, Коцюбинского и Славутича через Overpass API...")
    frames = []
    for place in SPECIAL_PLACES:
        gdf_place = overpass_relation_to_gdf(place["osm_id"], place)
        if gdf_place is not None:
            frames.append(gdf_place)
            logger.info(f"  + Получен полигон: {place['name_uk']}")
        else:
            logger.warning(f"  - Не удалось получить полигон: {place['name_uk']}")

    if not frames:
        return gpd.GeoDataFrame(
            columns=["name_uk", "name_en", "osm_id", "kind", "geometry"],
            crs=CRS_WGS84,
        )

    combined = fix_geometries(gpd.pd.concat(frames, ignore_index=True))
    combined.to_file(cache_path, driver="GeoJSON")
    return combined


# ---------------------------------------------------------------------------
# 3. Обработка зоны ЛБЗ и временно оккупированных территорий
# ---------------------------------------------------------------------------

def extract_occupied_and_frontline(
    osint_path: Optional[Path],
    adm0_gdf: Optional[gpd.GeoDataFrame],
    simplify_tol: float,
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    Парсит GeoJSON-слой зон контроля (формат Liveuamap / OSINT) и формирует:
      1. occupied_zones.geojson — чистые полигоны временно оккупированных территорий
      2. frontline.geojson      — линия ЛБЗ (граница соприкосновения с подконтрольной территорией)
    """
    if not osint_path or not osint_path.exists():
        logger.warning(
            "OSINT-файл зон контроля (--osint-geojson) не передан или не найден. "
            "Будут созданы пустые корректные GeoJSON-слои."
        )
        empty_occ = gpd.GeoDataFrame(columns=["zone", "status", "geometry"], crs=CRS_WGS84)
        empty_fl = gpd.GeoDataFrame(columns=["type", "geometry"], crs=CRS_WGS84)
        return empty_occ, empty_fl

    logger.info(f"Обработка OSINT-слоя контроля: {osint_path.name}")
    raw_gdf = fix_geometries(gpd.read_file(osint_path))

    # Отделяем полигоны оккупации от возможных готовых линий
    poly_mask = raw_gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    line_mask = raw_gdf.geometry.geom_type.isin(["LineString", "MultiLineString"])

    occ_polys = raw_gdf[poly_mask].copy()
    occ_union = unary_union(occ_polys.geometry) if not occ_polys.empty else None

    if occ_union is not None:
        # Упрощаем геометрию оккупированных зон
        occ_simplified = occ_union.simplify(simplify_tol, preserve_topology=True)
        occ_gdf = gpd.GeoDataFrame(
            [{"zone": "occupied", "status": "temporarily_occupied", "geometry": occ_simplified}],
            crs=CRS_WGS84,
        )
    else:
        occ_gdf = gpd.GeoDataFrame(columns=["zone", "status", "geometry"], crs=CRS_WGS84)

    # Извлечение линии боевого соприкосновения (ЛБЗ)
    frontline_geom = None
    if occ_union is not None and adm0_gdf is not None and not adm0_gdf.empty:
        ukr_boundary_poly = unary_union(adm0_gdf.geometry)
        # Линия ЛБЗ = пересечение границы оккупированной зоны с внутренней частью страны
        # (исключая госграницу и морское побережье)
        inner_ukr = ukr_boundary_poly.buffer(-0.004)
        raw_fl = occ_union.boundary.intersection(inner_ukr)
        if not raw_fl.is_empty:
            frontline_geom = raw_fl.simplify(simplify_tol, preserve_topology=True)
    elif line_mask.any():
        # Если в исходном файле уже была передана линия фронта
        fl_union = unary_union(raw_gdf[line_mask].geometry)
        frontline_geom = fl_union.simplify(simplify_tol, preserve_topology=True)

    if frontline_geom is not None and not frontline_geom.is_empty:
        if isinstance(frontline_geom, MultiLineString):
            frontline_geom = linemerge(frontline_geom)
        fl_gdf = gpd.GeoDataFrame(
            [{"type": "frontline_lbz", "geometry": frontline_geom}],
            crs=CRS_WGS84,
        )
    else:
        fl_gdf = gpd.GeoDataFrame(columns=["type", "geometry"], crs=CRS_WGS84)

    return occ_gdf, fl_gdf


# ---------------------------------------------------------------------------
# 4. Генерация слоя городов (cities.geojson)
# ---------------------------------------------------------------------------

def build_cities_layer(local_cities: Optional[Path] = None) -> gpd.GeoDataFrame:
    """
    Формирует cities.geojson с украинскими названиями и рангом населения
    (rank: 1 — столица/миллионники, 2 — областные центры, 3 — районные/крупные города)
    для масштабирования подписей на карте.
    """
    if local_cities and local_cities.exists():
        logger.info(f"Загрузка городов из локального файла: {local_cities.name}")
        return fix_geometries(gpd.read_file(local_cities))

    logger.info("Формирование базового справочника крупных городов и областных центров Украины...")
    # Встроенный опорный список (работает полностью автономно даже без интернета)
    base_cities = [
        # (name_uk, rank, population_est, lon, lat, is_capital_or_oblast)
        ("Київ", 1, 2952301, 30.5234, 50.4501, "capital"),
        ("Харків", 1, 1421125, 36.2304, 49.9935, "oblast_center"),
        ("Одеса", 1, 1010537, 30.7233, 46.4825, "oblast_center"),
        ("Дніпро", 1, 968502, 35.0462, 48.4647, "oblast_center"),
        ("Донецьк", 1, 901645, 37.8029, 48.0159, "oblast_center"),
        ("Запоріжжя", 2, 710052, 35.1396, 47.8388, "oblast_center"),
        ("Львів", 2, 717273, 24.0297, 49.8397, "oblast_center"),
        ("Кривий Ріг", 2, 603904, 33.3918, 47.9105, "raion_center"),
        ("Миколаїв", 2, 470011, 31.9946, 46.9750, "oblast_center"),
        ("Маріуполь", 2, 425681, 37.5434, 47.0971, "raion_center"),
        ("Луганськ", 2, 397677, 39.3078, 48.5740, "oblast_center"),
        ("Вінниця", 2, 369739, 28.4682, 49.2331, "oblast_center"),
        ("Сімферополь", 2, 340540, 34.1024, 44.9521, "adm_center"),
        ("Севастополь", 2, 342451, 33.5254, 44.6167, "special_city"),
        ("Херсон", 2, 279131, 32.6169, 46.6354, "oblast_center"),
        ("Полтава", 2, 279593, 34.5514, 49.5883, "oblast_center"),
        ("Чернігів", 2, 282747, 31.2893, 51.4982, "oblast_center"),
        ("Черкаси", 2, 269836, 32.0598, 49.4444, "oblast_center"),
        ("Житомир", 2, 261624, 28.6587, 50.2547, "oblast_center"),
        ("Суми", 2, 256474, 34.7981, 50.9077, "oblast_center"),
        ("Хмельницький", 2, 274452, 26.9871, 49.4230, "oblast_center"),
        ("Чернівці", 2, 264298, 25.9352, 48.2921, "oblast_center"),
        ("Рівне", 2, 243873, 26.2516, 50.6199, "oblast_center"),
        ("Івано-Франківськ", 2, 238196, 24.7111, 48.9226, "oblast_center"),
        ("Кам'янське", 3, 226845, 34.6130, 48.5162, "raion_center"),
        ("Кропивницький", 2, 219676, 32.2623, 48.5079, "oblast_center"),
        ("Тернопіль", 2, 225004, 25.5948, 49.5535, "oblast_center"),
        ("Луцьк", 2, 215986, 25.3254, 50.7472, "oblast_center"),
        ("Кременчук", 3, 215271, 33.4100, 49.0680, "raion_center"),
        ("Біла Церква", 3, 207273, 30.1180, 49.7968, "raion_center"),
        ("Ужгород", 2, 115449, 22.2879, 48.6208, "oblast_center"),
        ("Славутич", 3, 24464, 30.7503, 51.5222, "enclave_city"),
        ("Коцюбинське", 3, 17623, 30.3350, 50.4900, "enclave"),
    ]

    from shapely.geometry import Point

    rows = [
        {
            "name_uk": name,
            "rank": rank,
            "population": pop,
            "type": ctype,
            "geometry": Point(lon, lat),
        }
        for name, rank, pop, lon, lat, ctype in base_cities
    ]
    return gpd.GeoDataFrame(rows, crs=CRS_WGS84)


# ---------------------------------------------------------------------------
# 5. Топологическая оптимизация и сохранение TopoJSON
# ---------------------------------------------------------------------------

def export_admin_topojson(
    admin_layers: Dict[str, gpd.GeoDataFrame],
    special_gdf: gpd.GeoDataFrame,
    out_path: Path,
    simplify_tol: float,
) -> None:
    """
    Объединяет административные слои в единый TopoJSON с сохранением
    общей топологии (без щелей и разрывов между областями).
    """
    names: List[str] = []
    data_list: List[gpd.GeoDataFrame] = []

    for key in ("adm0", "adm1", "adm2"):
        gdf = admin_layers.get(key)
        if gdf is not None and not gdf.empty:
            names.append(key)
            data_list.append(gdf)

    if special_gdf is not None and not special_gdf.empty:
        names.append("special_places")
        data_list.append(special_gdf)

    if not data_list:
        logger.warning("Нет административных слоев для сохранения в ukraine_admin.topojson.")
        return

    logger.info(
        f"Построение топологии ({', '.join(names)}) с упрощением epsilon={simplify_tol}..."
    )
    topology = tp.Topology(
        data=data_list,
        object_name=names,
        prequantize=True,
        topoquantize=1e5,
        topology=True,
    )
    simplified = topology.toposimplify(
        epsilon=simplify_tol,
        simplify_with="shapely",
        prevent_oversimplify=True,
    )
    simplified.to_json(str(out_path))
    logger.info(f"Сохранен: {out_path}")


# ---------------------------------------------------------------------------
# Точка входа CLI
# ---------------------------------------------------------------------------

def print_stats(files: List[Path]) -> None:
    """Выводит сводную таблицу размеров итоговых файлов."""
    logger.info("=" * 60)
    logger.info("СТАТИСТИКА ИТОГОВЫХ ФАЙЛОВ В /data/:")
    total = 0
    for fpath in files:
        if fpath.exists():
            sz = fpath.stat().st_size
            total += sz
            logger.info(f"  - {fpath.name:<26} : {format_size(sz):>10}")
        else:
            logger.info(f"  - {fpath.name:<26} : отсутствует")
    logger.info("-" * 60)
    logger.info(f"  ИТОГО                      : {format_size(total):>10}")
    logger.info("=" * 60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Сборка автономного набора геоданных Украины для веб-карты."
    )
    parser.add_argument(
        "--hdx-dir",
        type=Path,
        default=None,
        help="Путь к локальной папке с распакованными файлами OCHA HDX (ADM0/1/2).",
    )
    parser.add_argument(
        "--special-geojson",
        type=Path,
        default=None,
        help="Локальный GeoJSON с полигонами Киева, Коцюбинского и Славутича.",
    )
    parser.add_argument(
        "--osint-geojson",
        type=Path,
        default=None,
        help="Локальный GeoJSON с зонами контроля (формат Liveuamap / OSINT).",
    )
    parser.add_argument(
        "--cities-geojson",
        type=Path,
        default=None,
        help="Локальный GeoJSON с городами (если не указан — используется встроенный список).",
    )
    parser.add_argument(
        "--simplify",
        type=float,
        default=0.002,
        help="Допуск упрощения геометрии в градусах (по умолчанию: 0.002).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_directories()

    try:
        # 1. Административные границы (OCHA HDX)
        admin_layers = prepare_admin_boundaries(args.hdx_dir)

        # 2. Специальные города и анклавы (OSM)
        special_gdf = fetch_special_places(args.special_geojson)

        # 3. Топологический экспорт ukraine_admin.topojson
        topo_out = OUTPUT_DIR / "ukraine_admin.topojson"
        export_admin_topojson(
            admin_layers=admin_layers,
            special_gdf=special_gdf,
            out_path=topo_out,
            simplify_tol=args.simplify,
        )

        # 4. Оккупированные территории и ЛБЗ
        occ_gdf, fl_gdf = extract_occupied_and_frontline(
            osint_path=args.osint_geojson,
            adm0_gdf=admin_layers.get("adm0"),
            simplify_tol=args.simplify,
        )
        occ_out = OUTPUT_DIR / "occupied_zones.geojson"
        fl_out = OUTPUT_DIR / "frontline.geojson"
        occ_gdf.to_file(occ_out, driver="GeoJSON")
        fl_gdf.to_file(fl_out, driver="GeoJSON")

        # 5. Слой городов
        cities_gdf = build_cities_layer(args.cities_geojson)
        cities_out = OUTPUT_DIR / "cities.geojson"
        cities_gdf.to_file(cities_out, driver="GeoJSON")

        # 6. Итоговая статистика
        print_stats([topo_out, occ_out, fl_out, cities_out])
        return 0

    except Exception as exc:
        logger.exception(f"Критическая ошибка при сборке геоданных: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
