import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy.interpolate import griddata

##################################################
######## Resolution of the problem       #########
######## -Delta u + u =f in (0,1)x(0,1)  #########
######## du=0 on 2,3 \Omega              #########
######## u=0  on 1,4 \Omega              #########
######## with finite volumes             #########
##################################################


# Second member
def f(x,y): 
    return (np.pi**2)*np.sin(np.pi*x/2)*np.sin(np.pi*y/2) + np.sin(np.pi*x/2)*np.sin(np.pi*y/2)

# Exact solution
def u_exact(x,y):
    return np.sin(np.pi*x/2)*np.sin(np.pi*y/2)

# Triangle area from the coordinates of the 3 vertices (p=[x1 y1;x2 y2;x3 y3])
def compute_area_triangle(p):
    p=np.transpose(p)
    return abs(((p[0,1]*p[1,2]-p[1,1]*p[0,2])-(p[0,0]*p[1,2]-p[1,0]*p[0,2])+(p[0,0]*p[1,1]-p[1,0]*p[0,1]))/2)

# Read a file
def read_file(name,nb_col):
    my_file=open(name,"r")
    nb_line=0
    while my_file.readline():
        nb_line+=1
    my_file.close()

    my_file=open(name,"r")
    vect_full=my_file.read()
    my_file.close()
    
    vect=np.zeros((nb_line,nb_col))

    for i in range(nb_line):
        line = vect_full.split("\n")[i]
        line = line.split(" ")

        for j in range(nb_col):
            vect[i,j]=float(line[j])
            
    return  vect,nb_line

################################################################
#################  program  ####################################
################################################################

# Recover the mesh
pt,nb_dof=read_file("control_points.txt",2)

vertices,nb_vertices=read_file("vertices.txt",2)

edge_vertices, nb_edge=read_file("edge_vertices.txt",2)
edge_vertices=edge_vertices.astype(int)

edge_points, nb_edge2=read_file("edge_points.txt",2)
edge_points=edge_points.astype(int)


# Build the matrix and the second member
A=np.zeros((nb_dof,nb_dof))
B=np.zeros(nb_dof)

for edge in range(nb_edge):
    
    v1=edge_vertices[edge,0]
    v2=edge_vertices[edge,1]
    x1=vertices[v1,:]
    x2=vertices[v2,:]
    sigma=np.linalg.norm(x2-x1)
    
    if edge_points[edge,1]>=0:
        # internal edge
        elem1=edge_points[edge,0]
        elem2=edge_points[edge,1]
        xK=pt[elem1,:]
        xL=pt[elem2,:]
        d_sigma=np.linalg.norm(xK-xL)

        triK=np.array([x1,x2,xK])
        triL=np.array([x1,x2,xL])

        areaK=compute_area_triangle(triK)
        areaL=compute_area_triangle(triL)

        A[elem1,elem1]+=sigma/d_sigma + areaK
        A[elem2,elem2]+=sigma/d_sigma + areaL
        A[elem1,elem2]-=sigma/d_sigma
        A[elem2,elem1]-=sigma/d_sigma

        B[elem1]+=areaK*f(xK[0],xK[1])
        B[elem2]+=areaL*f(xL[0],xL[1])
        
    else:
        # external edge
        elem1=edge_points[edge,0]
        bd=edge_points[edge,1]
        xK=pt[elem1,:]

        tri_b=np.array([x1,x2,xK])
        area_b=compute_area_triangle(tri_b)

        d_sigma=2*area_b/sigma

        if bd in [-2,-3]:
            A[elem1,elem1] += area_b
            B[elem1]+=area_b*f(xK[0],xK[1])
        else:
            A[elem1,elem1]+=sigma/d_sigma + area_b
            B[elem1]+=area_b*f(xK[0],xK[1])

resu=np.zeros(nb_dof)
resu=np.linalg.solve(A,B)

############ Plot the solutions ############
# discretization plot
Lx=np.max(pt[:,0])
Nx=501
pasx=Lx/(Nx-1)
x=np.linspace(0,Lx,Nx)

Ly=np.max(pt[:,1])
Ny=501
pasy=Ly/(Ny-1)
y=np.linspace(0,Ly,Ny)

[ynew,xnew]=np.meshgrid(y,x)

# numerical solution
grid_uapprox=griddata(pt,resu,(xnew,ynew),method='linear')

fig = plt.figure()
ax = fig.add_subplot(projection = '3d')
ax.plot_surface(xnew,ynew,grid_uapprox,cmap=cm.coolwarm)

# exact solution
resu_exact=np.zeros(nb_dof)
resu_exact=u_exact(pt[:,0],pt[:,1])
grid_uexact=griddata(pt,resu_exact,(xnew,ynew),method='linear')

fig = plt.figure()
ax = fig.add_subplot(projection = '3d')
ax.plot_surface(xnew,ynew,grid_uexact,cmap=cm.coolwarm)

plt.show()