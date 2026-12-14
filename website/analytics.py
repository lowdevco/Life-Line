import heapq
from math import asin, cos, radians, sin, sqrt

from .priority_model import LEVELS, load_model, predict_proba

ROAD_ACCESS = {'Good': 'Open', 'Damaged': 'Restricted', 'Blocked': 'Blocked'}
ACCESS_RISK = {'Open': 0.0, 'Restricted': 0.5, 'Blocked': 1.0}
TRANSPORT = {
    'Open': 'Road convoy',
    'Restricted': 'Light 4x4 vehicles',
    'Blocked': 'Airlift / on foot',
}
DAMAGE_SEVERITY = {'no_damage': 0.0, 'minor_damage': 1 / 3, 'major_damage': 2 / 3, 'destroyed': 1.0}
UNASSESSED_DAMAGE = 0.5  # an unassessed village must not rank as undamaged
DISASTER_SEVERITY = {'Low': 0.25, 'Medium': 0.5, 'High': 0.75, 'Critical': 1.0}
DAMAGE_TO_ROAD = {
    'no_damage': 'Open',
    'minor_damage': 'Restricted',
    'major_damage': 'Blocked',
    'destroyed': 'Blocked',
}
ROAD_PENALTY = {'Open': 1.0, 'Restricted': 1.5}


def roads_by_village(roads):
    found = {}
    for road in roads:
        found.setdefault(road.from_village_id, set()).add(road.condition)
        found.setdefault(road.to_village_id, set()).add(road.condition)
    return found


def village_access(village, connected=None):
    conditions = (connected or {}).get(village.id)
    if not conditions:
        return ROAD_ACCESS.get(village.road_condition, 'Restricted')
    for condition in ('Open', 'Restricted'):
        if condition in conditions:
            return condition
    return 'Blocked'


def village_features(village, access):
    population = max(village.population, 1)
    disaster = village.disaster
    return [
        min(village.injured_people / population, 1),
        min((village.children + village.elderly_people) / population, 1),
        min(village.injured_people / 200, 1),
        ACCESS_RISK[access],
        float(village.hospital_availability != 'Available'),
        DAMAGE_SEVERITY.get(village.damage_level, UNASSESSED_DAMAGE),
        DISASTER_SEVERITY.get(disaster.severity, 0.5) if disaster else 0.0,
    ]


def village_priorities(villages, roads=()):
    villages = list(villages)
    if not villages:
        return []
    connected = roads_by_village(roads)
    access = [village_access(v, connected) for v in villages]
    probabilities = predict_proba(load_model(), [village_features(v, a) for v, a in zip(villages, access)])
    rows = []
    for village, village_access_level, probs in zip(villages, access, probabilities):
        rows.append({
            'village': village,
            'score': round(100 * (probs[2] + 0.5 * probs[1]), 1),
            'level': LEVELS[int(probs.argmax())],
            'confidence': round(100 * float(probs.max()), 1),
            'probabilities': dict(zip(LEVELS, (round(100 * float(p), 1) for p in probs))),
            'access': village_access_level,
            'transport': TRANSPORT[village_access_level],
        })
    rows.sort(key=lambda row: row['score'], reverse=True)
    return rows


def road_counts(roads):
    return {status: sum(1 for road in roads if road.condition == status) for status in TRANSPORT}


def haversine_km(a, b):
    lat1, lon1, lat2, lon2 = map(radians, (*a, *b))
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * asin(sqrt(h))


def coordinates(villages):
    return {v.id: (v.latitude, v.longitude) for v in villages
            if v.latitude is not None and v.longitude is not None}


def build_graph(roads):
    graph = {}
    for road in roads:
        factor = ROAD_PENALTY.get(road.condition)
        if factor is None:
            continue
        cost = road.distance_km * factor
        graph.setdefault(road.from_village_id, []).append((road.to_village_id, cost, road))
        graph.setdefault(road.to_village_id, []).append((road.from_village_id, cost, road))
    return graph


def dijkstra(graph, source):
    dist = {source: 0.0}
    prev = {}
    heap = [(0.0, source)]
    while heap:
        d, node = heapq.heappop(heap)
        if d > dist[node]:
            continue
        for neighbour, cost, road in graph.get(node, ()):
            candidate = d + cost
            if candidate < dist.get(neighbour, float('inf')):
                dist[neighbour] = candidate
                prev[neighbour] = (node, road)
                heapq.heappush(heap, (candidate, neighbour))
    return dist, prev


def a_star(graph, start, goal, coords):
    """A* search; with no coordinates the heuristic is 0 and this is Dijkstra."""
    def h(node):
        if node in coords and goal in coords:
            return haversine_km(coords[node], coords[goal])
        return 0.0

    g = {start: 0.0}
    prev = {}
    heap = [(h(start), start)]
    closed = set()
    while heap:
        _, node = heapq.heappop(heap)
        if node in closed:
            continue
        closed.add(node)
        if node == goal:
            break
        for neighbour, cost, road in graph.get(node, ()):
            candidate = g[node] + cost
            if candidate < g.get(neighbour, float('inf')):
                g[neighbour] = candidate
                prev[neighbour] = (node, road)
                heapq.heappush(heap, (candidate + h(neighbour), neighbour))
    return g, prev, len(closed)


def _route(dist, prev, source, target):
    if target not in dist:
        return None
    legs = []
    node = target
    while node != source:
        parent, road = prev[node]
        legs.append((parent, node, road))
        node = parent
    legs.reverse()
    return {
        'legs': [
            {
                'from': road.from_village if road.from_village_id == a else road.to_village,
                'to': road.to_village if road.to_village_id == b else road.from_village,
                'distance_km': road.distance_km,
                'condition': road.condition,
            }
            for a, b, road in legs
        ],
        'distance_km': round(sum(road.distance_km for _, _, road in legs), 1),
        'cost': round(dist[target], 1),
    }


def shortest_route(roads, start_id, end_id, coords=None):
    graph = build_graph(roads)
    g, prev, explored = a_star(graph, start_id, end_id, coords or {})
    route = _route(g, prev, start_id, end_id)
    if route:
        route['explored'] = explored
        route['dijkstra_explored'] = a_star(graph, start_id, end_id, {})[2]
    return route


def nearest(roads, target_id, candidate_ids):
    """Closest candidate to target; the returned route runs candidate -> target."""
    graph = build_graph(roads)
    best = None
    for candidate in set(candidate_ids):
        dist, prev = dijkstra(graph, candidate)
        if target_id in dist and (best is None or dist[target_id] < best[1]['cost']):
            best = (candidate, _route(dist, prev, candidate, target_id))
    return best


def dispatch_plan(villages, resources, roads):
    depots = {r.village_id: r.village for r in resources
              if r.village_id and r.availability == 'Available' and r.quantity}
    plan = []
    for stop, row in enumerate(village_priorities(villages, roads), start=1):
        found = nearest(roads, row['village'].id, depots)
        row['stop'] = stop
        row['depot'] = depots[found[0]] if found else None
        row['route'] = found[1] if found else None
        plan.append(row)
    return plan, list(depots.values())
