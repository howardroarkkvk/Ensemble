import matplotlib.pyplot as plt
import numpy as np

fig,axes=plt.subplots(2,2,figsize=(8,8))

def draw_target(ax,points,title):
    for radius in [1,2,3]:
        circle=plt.Circle((0,0),radius=radius,color='black',fill=False,linewidth=1) # this creates the circle shape
        ax.add_artist(circle) # this places the circle on the plot...

    ax.scatter(points[:,0],points[:,1],color='red',s=40)
    ax.set_xlim(-3.5,3.5)
    ax.set_ylim(-3.5,3.5)
    ax.set_aspect('equal',adjustable='box')
    ax.set_title(title,fontsize=12)
    ax.axis('off')
rng=np.random.default_rng(42)
points1=rng.normal(loc=0,scale=0.3,size=(20,2))
draw_target(axes[0,0],points1,'Low Bias - Low Variance - (Accurate and Consistant)')
points2=rng.normal(loc=[2,2],scale=0.3,size=(20,2))
draw_target(axes[0,1],points2,'High Bias - Low Variance - (Consistantly Wrong)')
points3=rng.normal(loc=0,scale=1.2,size=(20,2))
draw_target(axes[1,0],points3,'Low Bias - High Variance - (Accurate on avg, inconsistant...)')
points4=rng.normal(loc=[2,2],scale=1.2,size=(20,2))
draw_target(axes[1,1],points4,'High Bias - High Variance - (Wrong and inconsistant...)')



plt.suptitle("Bias vs Variance (Archery Analogy)",fontsize=16)
plt.tight_layout(rect=[0,0,1,0.96])
plt.show()



