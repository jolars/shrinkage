//! Iterative Dinic minimum cuts with integer capacities.

#[derive(Clone, Debug)]
struct Arc<T> {
    to: usize,
    capacity: T,
}

#[derive(Clone, Debug)]
pub(in crate::penalty) struct Flow<T> {
    arcs: Vec<Arc<T>>,
    adjacency: Vec<Vec<usize>>,
    level: Vec<usize>,
    queue: Vec<usize>,
    cursor: Vec<usize>,
    path: Vec<usize>,
}

impl<T> Flow<T>
where
    T: Clone + Default + Ord,
    for<'a> T: std::ops::AddAssign<&'a T> + std::ops::SubAssign<&'a T>,
{
    pub(in crate::penalty) fn new() -> Self {
        Self {
            arcs: Vec::new(),
            adjacency: Vec::new(),
            level: Vec::new(),
            queue: Vec::new(),
            cursor: Vec::new(),
            path: Vec::new(),
        }
    }

    pub(in crate::penalty) fn reset(&mut self, n: usize) {
        self.arcs.clear();
        self.adjacency.resize_with(n, Vec::new);
        self.adjacency.iter_mut().for_each(Vec::clear);
        self.level.resize(n, usize::MAX);
        self.cursor.resize(n, 0);
    }

    pub(in crate::penalty) fn edge(&mut self, from: usize, to: usize, capacity: T) {
        let index = self.arcs.len();
        self.adjacency[from].push(index);
        self.adjacency[to].push(index + 1);
        self.arcs.push(Arc { to, capacity });
        self.arcs.push(Arc {
            to: from,
            capacity: T::default(),
        });
    }

    pub(in crate::penalty) fn pair(&mut self, i: usize, j: usize, capacity: T) {
        self.edge(i, j, capacity.clone());
        self.edge(j, i, capacity);
    }

    /// The minimum over the auxiliary sides pays one capacity for a split.
    pub(in crate::penalty) fn range(
        &mut self,
        mut vertices: impl ExactSizeIterator<Item = usize>,
        next_auxiliary: &mut usize,
        capacity: T,
    ) {
        debug_assert!(vertices.len() >= 2);
        if vertices.len() == 2 {
            let i = vertices.next().unwrap();
            let j = vertices.next().unwrap();
            self.pair(i, j, capacity);
            return;
        }
        let lower = *next_auxiliary;
        let upper = lower + 1;
        *next_auxiliary += 2;
        for j in vertices {
            self.edge(j, lower, capacity.clone());
            self.edge(upper, j, capacity.clone());
        }
        self.edge(lower, upper, capacity);
    }

    pub(in crate::penalty) fn cut(&mut self, source: usize, sink: usize) {
        loop {
            self.level.fill(usize::MAX);
            self.level[source] = 0;
            self.queue.clear();
            self.queue.push(source);
            let mut head = 0;
            while head < self.queue.len() {
                let node = self.queue[head];
                head += 1;
                for &edge in &self.adjacency[node] {
                    let arc = &self.arcs[edge];
                    if arc.capacity > T::default() && self.level[arc.to] == usize::MAX {
                        self.level[arc.to] = self.level[node] + 1;
                        self.queue.push(arc.to);
                    }
                }
            }
            if self.level[sink] == usize::MAX {
                return;
            }
            self.cursor.fill(0);
            self.path.clear();
            let mut node = source;
            loop {
                if node == sink {
                    let mut amount = &self.arcs[self.path[0]].capacity;
                    for &edge in &self.path[1..] {
                        if &self.arcs[edge].capacity < amount {
                            amount = &self.arcs[edge].capacity;
                        }
                    }
                    let amount = amount.clone();
                    for &edge in &self.path {
                        self.arcs[edge].capacity -= &amount;
                        self.arcs[edge ^ 1].capacity += &amount;
                    }
                    self.path.clear();
                    node = source;
                    continue;
                }
                let Some(&edge) = self.adjacency[node].get(self.cursor[node]) else {
                    let Some(previous) = self.path.pop() else {
                        break;
                    };
                    node = self.arcs[previous ^ 1].to;
                    self.cursor[node] += 1;
                    continue;
                };
                let arc = &self.arcs[edge];
                if arc.capacity > T::default() && self.level[arc.to] == self.level[node] + 1 {
                    self.path.push(edge);
                    node = arc.to;
                } else {
                    self.cursor[node] += 1;
                }
            }
        }
    }

    pub(in crate::penalty) fn reached(&self, node: usize) -> bool {
        self.level[node] != usize::MAX
    }

    pub(in crate::penalty) fn saturated(&self, source: usize) -> bool {
        self.adjacency[source]
            .iter()
            .all(|&edge| self.arcs[edge].capacity == T::default())
    }
}
