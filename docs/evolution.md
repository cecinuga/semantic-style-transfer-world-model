# Evolution of the SSTWM Architecture

## No Free Lunch Theorem
The No Free Lunch (NFL) theorem in this context states that

Considering:
- $S$ as the silhouette of the source object
- $O$ as the object to transfer
- $\text{world}$ as the world the object comes from

$$
p(O \mid \text{world}, S) \propto p(S \mid O)\, p(O \mid \text{world})
$$

Since $p(O \mid \text{world})$ is strictly dependent on $O$, to transfer the semantics of $O$ we need a dataset that contain $O$ in $world$.

This is a huge limitation to 
- Generalization 
- Dataset (since we need a lot of data, and consequentialy a lot of weights)
