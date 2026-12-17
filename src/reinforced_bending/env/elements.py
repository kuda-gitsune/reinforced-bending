"""Elemental bending definitions, fighter profiles, and ability specifications."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Element(IntEnum):
    """The four classical bending elements plus the Avatar master."""

    WATER = 0
    EARTH = 1
    FIRE = 2
    AIR = 3
    AVATAR = 4


BASE_ELEMENTS: tuple[Element, ...] = (
    Element.WATER,
    Element.EARTH,
    Element.FIRE,
    Element.AIR,
)

ELEMENT_NAMES: dict[Element, str] = {
    Element.WATER: "water",
    Element.EARTH: "earth",
    Element.FIRE: "fire",
    Element.AIR: "air",
    Element.AVATAR: "avatar",
}

NAME_TO_ELEMENT: dict[str, Element] = {v: k for k, v in ELEMENT_NAMES.items()}
NAME_TO_ELEMENT.update(
    {
        "kitara": Element.WATER,
        "tofu": Element.EARTH,
        "zoku": Element.FIRE,
        "tenzo": Element.AIR,
        "ango": Element.AVATAR,
    }
)


@dataclass(frozen=True, slots=True)
class AbilitySpec:
    """Metadata for a single ability slot (cooldown and chi cost)."""

    name: str
    cooldown: float
    chi_cost: float


@dataclass(frozen=True, slots=True)
class BenderProfile:
    """Physical attributes, visual palette, and three-slot kit for an elemental bender."""

    element: Element
    fighter_name: str
    title: str
    max_hp: float
    max_speed: float
    accel: float
    mass: float
    primary_color: tuple[int, int, int]
    secondary_color: tuple[int, int, int]
    glow_color: tuple[int, int, int]
    abilities: tuple[AbilitySpec, AbilitySpec, AbilitySpec]


# Ability kits for the four core elements (also used by Ango when channeling that element).
ELEMENT_ABILITIES: dict[Element, tuple[AbilitySpec, AbilitySpec, AbilitySpec]] = {
    Element.WATER: (
        AbilitySpec("Water Whip", cooldown=0.55, chi_cost=14.0),
        AbilitySpec("Water Vortex", cooldown=2.40, chi_cost=24.0),
        AbilitySpec("Ice Shards", cooldown=1.80, chi_cost=26.0),
    ),
    Element.EARTH: (
        AbilitySpec("Boulder", cooldown=0.90, chi_cost=20.0),
        AbilitySpec("Earth Wall", cooldown=2.20, chi_cost=22.0),
        AbilitySpec("Seismic Slam", cooldown=2.80, chi_cost=30.0),
    ),
    Element.FIRE: (
        AbilitySpec("Fireball", cooldown=0.60, chi_cost=16.0),
        AbilitySpec("Flame Dash", cooldown=1.90, chi_cost=22.0),
        AbilitySpec("Fire Nova", cooldown=2.50, chi_cost=28.0),
    ),
    Element.AIR: (
        AbilitySpec("Air Gust", cooldown=0.45, chi_cost=12.0),
        AbilitySpec("Cyclone Dash", cooldown=1.35, chi_cost=16.0),
        AbilitySpec("Tornado", cooldown=3.00, chi_cost=28.0),
    ),
}

AVATAR_SWITCH_COOLDOWN = 0.25
AVATAR_SWITCH_CHI_COST = 4.0

BENDER_PROFILES: dict[Element, BenderProfile] = {
    Element.WATER: BenderProfile(
        element=Element.WATER,
        fighter_name="Kitara",
        title="Waterbender",
        max_hp=100.0,
        max_speed=5.6,
        accel=26.0,
        mass=1.00,
        primary_color=(41, 182, 246),
        secondary_color=(2, 119, 189),
        glow_color=(129, 212, 250),
        abilities=ELEMENT_ABILITIES[Element.WATER],
    ),
    Element.EARTH: BenderProfile(
        element=Element.EARTH,
        fighter_name="Tofu",
        title="Earthbender",
        max_hp=120.0,
        max_speed=4.8,
        accel=23.0,
        mass=1.35,
        primary_color=(102, 187, 106),
        secondary_color=(121, 85, 72),
        glow_color=(165, 214, 167),
        abilities=ELEMENT_ABILITIES[Element.EARTH],
    ),
    Element.FIRE: BenderProfile(
        element=Element.FIRE,
        fighter_name="Zoku",
        title="Firebender",
        max_hp=95.0,
        max_speed=6.0,
        accel=28.5,
        mass=0.95,
        primary_color=(255, 87, 34),
        secondary_color=(255, 179, 0),
        glow_color=(255, 138, 101),
        abilities=ELEMENT_ABILITIES[Element.FIRE],
    ),
    Element.AIR: BenderProfile(
        element=Element.AIR,
        fighter_name="Tenzo",
        title="Airbender",
        max_hp=90.0,
        max_speed=6.8,
        accel=32.0,
        mass=0.82,
        primary_color=(224, 247, 250),
        secondary_color=(255, 183, 77),
        glow_color=(178, 235, 242),
        abilities=ELEMENT_ABILITIES[Element.AIR],
    ),
    Element.AVATAR: BenderProfile(
        element=Element.AVATAR,
        fighter_name="Ango",
        title="Avatar",
        max_hp=105.0,
        max_speed=5.8,
        accel=27.5,
        mass=1.00,
        primary_color=(128, 222, 234),
        secondary_color=(255, 213, 79),
        glow_color=(255, 245, 157),
        abilities=ELEMENT_ABILITIES[Element.AIR],
    ),
}


def parse_element(name_or_elem: str | Element) -> Element:
    """Resolve an element or fighter name ('water', 'kitara', etc.) into Element."""
    if isinstance(name_or_elem, Element):
        return name_or_elem
    key = name_or_elem.strip().lower()
    if key not in NAME_TO_ELEMENT:
        valid = ", ".join(sorted(NAME_TO_ELEMENT.keys()))
        raise ValueError(f"Unknown element or fighter '{name_or_elem}'. Valid: {valid}")
    return NAME_TO_ELEMENT[key]


def get_ability_spec(active_element: Element, slot: int) -> AbilitySpec:
    """Return the AbilitySpec for active_element (0..3) and slot in {1, 2, 3}."""
    return ELEMENT_ABILITIES[active_element][slot - 1]
